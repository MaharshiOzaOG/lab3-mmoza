#!/usr/bin/env python3
"""Make RAG data v2: built so that guessing and position shortcuts do NOT work.

Why v2: the v1 RAG model scored 100% by copying the asked kind of word from passage 1, and could not answer
anything written differently (runs/rag_audit/). v1 data allowed that: right card always first, one sentence form
per fact, one question form per fact, no wrong-but-similar words, no "not in the text" questions.

What v2 does against each shortcut:
  - Position:        the right passage is 1st, 2nd or 3rd at random. The other two are about LOOK-ALIKE people
                     (same first name or same last name), written the same way.
  - Name check:      some wrong passages mention the asked person too (as a friend or classmate).
  - Word kind:       most facts come with a TRAP sentence holding another word of the same kind
                     ("Her bike is red. Her favorite color is blue.", "She does not like soup."), in random order.
  - Not in the text: 20% of questions have the answer "not in the text" (person missing, or fact not given,
                     or a trap word only). The model must learn to say so, not invent.
  - Wording:         4 passage styles (fact card, short story, diary in "I", note "Key: value"), several sentence
                     forms per fact, several question wordings per fact. Names, pronouns and first names vary.
  - Test separate:   test people have names never used in training, test passages use ONLY sentence forms never
                     used in training, test questions use ONLY wordings never used in training, and half the test
                     people have answer words never used in training (e.g. "silver", "Moon Harbor").

Files written to --out (the script refuses to overwrite an existing folder):
  people_<split>.jsonl     the facts of each person
  passages_<split>.jsonl   {"id", "person", "style", "text"}  (the knowledge base)
  corpus_<split>.txt       the same passages, blank-line separated (for BM25 search)
  <split>.jsonl            {"id", "question", "answer", "passage_ids" [3], "gold" (0/1/2, -1 = none),
                            "kind", "case", "q_form", "new_values"}
  DATA_LABEL.txt           what this data is, sizes, and the shortcut checks (from check_rag_data_v2.py)
Splits: train (training), dev (new people, training forms: for choosing a model), test (everything new).

Usage:  .venv\\Scripts\\python.exe scripts\\make_rag_data_v2.py --out output\\rag_v2
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NOT_IN_TEXT = "not in the text"

# ------------------------------------------------------------------ names (train and test never share a name)
TRAIN_FIRST = ["Lily", "Tom", "Ben", "Mia", "Sam", "Anna", "Sue", "Tim", "Lucy", "Jack", "Emma", "Leo", "Zoe", "Kim",
               "Bob", "Amy", "Dan", "Ella", "Finn", "Jake", "Lola", "Mark", "Nina", "Owen", "Rosa", "Ryan", "Sara",
               "Toby", "Ruby", "Jill", "Pete", "Kate", "Nick", "Molly", "Eli", "Ivy", "Joe", "Max", "Adam", "Beth",
               "Carl", "Dora", "Evan", "Gus", "Ian", "Lena", "Matt", "Nell", "Olga", "Paul", "Rita", "Seth", "Tara",
               "Vera", "Yara", "Abby", "Alex", "Cara", "Dean", "Erin", "Gabe", "Hank", "Jade", "Kyle", "Leah",
               "Luke", "Maya", "Noah", "Olive", "Pam", "Rhea", "Sid", "Tess", "Uma", "Vic", "Wade", "Zack",
               "Bea", "Cody", "Dina"]
TRAIN_LAST = ["Abbott", "Barker", "Carter", "Dalton", "Ellis", "Fisher", "Garcia", "Harper", "Ingram", "Jensen",
              "Keller", "Lawson", "Mercer", "Norris", "Olsen", "Porter", "Quinn", "Ramsey", "Sutton", "Tucker",
              "Upton", "Vance", "Walsh", "Yates", "Archer", "Chandler", "Dawson", "Emerson", "Foster", "Gibson",
              "Hayes", "Irwin", "Jordan", "Kirby", "Lowell", "Moreno", "Nolan", "Ortiz", "Palmer", "Reyes",
              "Shelton", "Turner", "Vaughn", "Warren", "Bailey", "Coleman", "Doyle", "Everett", "Fleming",
              "Griffin", "Holland", "Jarvis", "Lambert", "Morgan", "Newton", "Owens", "Pierce", "Rowe", "Sharpe",
              "Tate"]
TEST_FIRST = ["Zara", "Hugo", "Felix", "Nora", "Oscar", "Wren", "Milo", "Ravi", "Hana", "Omar", "Yuki", "Liam",
              "Ada", "Theo", "Cleo", "Arlo", "Esme", "Jonah", "Ines", "Kofi", "Lars", "Mira", "Nico", "Priya", "Soren"]
TEST_LAST = ["Quill", "Thornton", "Sato", "Okafor", "Lindqvist", "Novak", "Haddad", "Kowalski", "Mendez", "Petrov",
             "Tanaka", "Vargas", "Ziegler", "Brandt", "Castillo", "Dubois", "Eriksen", "Ferreira", "Gallo", "Ibsen"]

# ------------------------------------------------------------------ answer words: (seen in training, test-only)
VALUES = {
    "animal": (["dog", "cat", "bird", "fish", "bunny", "frog", "turtle", "duck", "mouse", "pony"],
               ["goat", "lamb", "owl", "hamster", "snail", "parrot"]),
    "pet": (["Spot", "Fluffy", "Buddy", "Coco", "Daisy", "Rex", "Bubbles", "Pip", "Biscuit", "Pepper", "Shadow",
             "Muffin", "Ziggy", "Peanut", "Bingo", "Socks", "Patch", "Toffee", "Pudding", "Bandit"],
            ["Waffles", "Nugget", "Pickle", "Jelly", "Comet", "Mochi", "Zigzag", "Pretzel"]),
    "color": (["red", "blue", "green", "yellow", "pink", "purple", "orange", "white", "black", "brown"],
              ["silver", "gold", "gray", "violet", "teal", "navy"]),
    "food": (["apples", "cake", "cookies", "soup", "pizza", "bananas", "carrots", "pancakes", "grapes", "bread",
              "cheese", "rice", "noodles", "eggs", "ice cream"],
             ["mangoes", "plums", "popcorn", "yogurt", "pears", "peas"]),
    "town": (["Maple Town", "Pebble Bay", "Willow Creek", "Honey Farm", "Tulip Park", "Cozy Cove", "Sandy Beach",
              "Puddle Port", "Clover Meadow", "Teapot Town", "Acorn Village", "Pine Hollow", "River Bend"],
             ["Moon Harbor", "Glimmer City", "Fog Hollow", "Rainbow Ridge", "Copper Canyon", "Kettle Point"]),
    "transport": (["bus", "bike", "car", "train", "scooter", "boat"],
                  ["tram", "ferry", "wagon", "skateboard"]),
    "toy": (["kite", "ball", "teddy bear", "robot", "doll", "puzzle", "drum", "yo-yo", "whistle", "jump rope"],
            ["rocket", "xylophone", "pinwheel", "kaleidoscope"]),
    "age": (["four", "five", "six", "seven", "eight"], ["nine", "ten", "eleven"]),
    "fear": (["thunder", "the dark", "spiders", "big dogs", "loud noises", "bees", "ghosts", "deep water"],
             ["clowns", "snakes", "storms", "bats"]),
    "hobby": (["painting", "singing", "dancing", "swimming", "drawing", "reading", "skating", "fishing", "baking",
               "climbing"],
              ["knitting", "juggling", "gardening", "sewing"]),
}
GROUPS = ["pet", "color", "food", "town", "friend", "transport", "toy", "age", "fear", "hobby", "sibling"]
KINDS = ["animal", "pet", "color", "food", "town", "friend", "transport", "toy", "age", "fear", "hobby", "sibling"]
GROUP_OF = {k: ("pet" if k in ("animal", "pet") else k) for k in KINDS}

# ------------------------------------------------------------------ question wordings: (training, test-only)
QUESTIONS = {
    "animal": (["What kind of pet does {N} have?", "What animal is {N}'s pet?",
                "What type of animal does {N} keep as a pet?", "Which animal does {N} have as a pet?"],
               ["What sort of animal is the pet of {N}?", "{N} has a pet. What animal is it?"]),
    "pet": (["What is the name of {N}'s pet?", "What is {N}'s pet called?", "What name does {N}'s pet have?",
             "What do they call {N}'s pet?"],
            ["Tell me the name of {N}'s pet.", "{N} has a pet. What is its name?"]),
    "color": (["What is {N}'s favorite color?", "Which color does {N} like best?", "What color does {N} love the most?",
               "What is the favorite color of {N}?"],
              ["Which color is {N}'s favorite?", "{N} likes one color the most. Which one?"]),
    "food": (["What does {N} like to eat?", "What is {N}'s favorite food?", "Which food does {N} love?",
              "What food does {N} enjoy most?"],
             ["What is the food that {N} likes best?", "If you cook for {N}, what should you make?"]),
    "town": (["Where does {N} live?", "In which town does {N} live?", "What town is {N} from?",
              "Where is {N}'s home?"],
             ["Which place does {N} call home?", "Name the town where {N} lives."]),
    "friend": (["Who is {N}'s best friend?", "Who is the best friend of {N}?", "Which child is {N}'s best friend?",
                "Who does {N} like to play with most?"],
               ["Who is {N}'s closest friend?", "Name the best friend of {N}."]),
    "transport": (["How does {N} get to school?", "How does {N} go to school?", "What does {N} ride to school?",
                   "How does {N} travel to school?"],
                  ["Using which transport does {N} go to school?", "What does {N} take to get to school?"]),
    "toy": (["What is {N}'s favorite toy?", "Which toy does {N} like best?", "What toy does {N} love?",
             "What does {N} like to play with most?"],
            ["Which toy is {N}'s favorite?", "What is the toy that {N} loves most?"]),
    "age": (["How old is {N}?", "What is {N}'s age?", "How many years old is {N}?", "What age is {N}?"],
            ["How old is the child named {N}?", "{N} is how many years old?"]),
    "fear": (["What is {N} afraid of?", "What scares {N}?", "What is {N} scared of?", "What frightens {N}?"],
             ["What makes {N} afraid?", "Which thing is {N} most scared of?"]),
    "hobby": (["What is {N}'s hobby?", "What does {N} like to do for fun?", "What is {N}'s favorite thing to do?",
               "What activity does {N} enjoy?"],
              ["How does {N} like to spend free time?", "Which hobby does {N} have?"]),
    "sibling": (["What is the name of {N}'s {R}?", "What is {N}'s {R} called?", "Who is {N}'s {R}?",
                 "What is the name of the {R} of {N}?"],
                ["Tell me the name of {N}'s {R}.", "{N} has a {R}. What is the {R}'s name?"]),
}

# ------------------------------------------------------------------ passage sentences
# Each list is (training forms, test-only forms). Placeholders:
#   {who} subject at sentence start (full name, first name or She/He)   {who_} the same, inside a sentence
#   {Whos} possessive at sentence start (Lily Oak's / Lily's / Her)    {name} full or first name (never a pronoun)
#   {pos} her/his   {sub} she/he   {obj} her/him   {kid} girl/boy
#   {V} the person's value   {aV} with a/an   {X} a TRAP value of the same kind   {aX} with a/an
#   pet: {A} {aA} animal, {T} pet name; traps {XA} {aXA} {XT}.  sibling: {R} sister/brother
THIRD = {
    "pet": (["{who} has a pet {A} named {T}.", "{Whos} pet is {aA} called {T}.",
             "{who} takes care of a little {A}. The {A}'s name is {T}.", "At home, {who_} has {aA} named {T}."],
            ["{T} is the {A} that belongs to {name}.", "{who} loves {pos} {A}, {T}, more than anything."]),
    "color": (["{Whos} favorite color is {V}.", "{who} likes the color {V} best.",
               "Of all the colors, {who_} loves {V} the most.", "The color {name} likes most is {V}."],
              ["{who} always picks {V}, because it is {pos} favorite color.",
               "If {name} could paint the whole world, it would be {V}, {pos} favorite color."]),
    "food": (["{who} likes to eat {V}.", "{Whos} favorite food is {V}.", "{who} loves {V} more than any other food.",
              "When {name} is hungry, {sub} always asks for {V}."],
             ["Nothing makes {name} happier than a plate of {V}.", "For lunch, {who_} would pick {V} every single day."]),
    "town": (["{who} lives in {V}.", "{Whos} home is in {V}.", "{who} is a child who lives in {V}.",
              "{Whos} family lives in a small house in {V}."],
             ["The town where {name} lives is called {V}.", "{who} has lived in {V} since {sub} was a baby."]),
    "friend": (["{Whos} best friend is {V}.", "{who} and {V} are best friends.", "The best friend of {name} is {V}.",
                "{who} plays with {V}, {pos} best friend, every day."],
               ["{V} is the best friend of {name}.", "Every day after school, {who_} meets {pos} best friend {V}."]),
    "transport": (["{who} goes to school by {V}.", "Every morning, {who_} takes the {V} to school.",
                   "{who} gets to school by {V}.", "{Whos} way to school is by {V}."],
                  ["{who} travels to school by {V} each day.", "To get to school, {who_} uses the {V}."]),
    "toy": (["{Whos} favorite toy is {aV}.", "{who} likes to play with {pos} {V} best.",
             "The toy {name} loves most is {aV}.", "{who} takes {pos} {V} everywhere."],
            ["Of all {pos} toys, {who_} likes the {V} best.",
             "{who} got {aV} for {pos} birthday, and it is still {pos} favorite toy."]),
    "age": (["{who} is {V} years old.", "{who} is {V}.", "{Whos} age is {V}.", "{who} turned {V} this year."],
            ["{who} had a birthday last week and is now {V} years old.", "At {V} years old, {who_} is the youngest in {pos} class."]),
    "fear": (["{who} is afraid of {V}.", "{who} is scared of {V}.", "{V} scares {name} more than anything.",
              "The thing {name} fears most is {V}."],
             ["Even though {sub} is brave, {name} is afraid of {V}.", "{who} hides under the bed because of {V}."]),
    "hobby": (["{Whos} hobby is {V}.", "{who} loves {V}.", "In {pos} free time, {who_} likes {V}.",
               "{who} spends every Saturday {V}."],
              ["The thing {name} likes to do most is {V}.", "{who} joined a {V} club at school."]),
    "sibling": (["{who} has a {R} named {V}.", "{Whos} {R} is called {V}.", "{who} lives with {pos} little {R}, {V}.",
                 "{V} is {name}'s {R}."],
                ["{who} shares a room with {pos} {R} {V}.", "Every night, {who_} reads a story to {pos} {R}, {V}."]),
}
THIRD_TRAPS = {
    "pet": (["The neighbor next door has {aXA} named {XT}.", "{who} once fed {aXA} named {XT} at the farm.",
             "{Whos} cousin owns {aXA} called {XT}."],
            ["Last summer, {who_} looked after a friend's {XA}, {XT}."]),
    "color": (["{Whos} bike is {X}.", "{who} has {aX} hat, but that is not {pos} favorite color.",
               "{Whos} mom likes {X} best."],
              ["The door of {name}'s house is painted {X}.", "{who} wore {aX} coat today."]),
    "food": (["{who} does not like {X}.", "{Whos} dad cooked {X} for dinner, but {sub} did not want any.",
              "{who} gave {pos} {X} to a friend."],
             ["{who} tried {X} once and did not enjoy it.", "{who} is not allowed to eat {X}."]),
    "town": (["{who} was born in {X}, but the family moved away.", "{Whos} grandma lives in {X}.",
              "Last summer, {who_} visited {X}."],
             ["{Whos} school trip went to {X}.", "{who} would like to live in {X} one day."]),
    "friend": (["{who} sometimes plays with {X}.", "{who} sits next to {X} in class.", "{X} lives next door to {name}."],
               ["{who} had a fight with {X} last week.", "{who} used to play with {X}, but {X} moved away."]),
    "transport": (["{Whos} mom goes to work by {X}.", "On weekends, the family travels by {X}.",
                   "{Whos} cousin goes to school by {X}."],
                  ["{who} has never gone anywhere by {X}.", "{who} dreams of going to school by {X} one day."]),
    "toy": (["{who} lost {pos} {X} at the park.", "{Whos} cousin has {aX}.", "{who} does not play with {pos} old {X} any more."],
            ["{who} broke {aX} last week.", "{who} wants {aX} for {pos} next birthday."]),
    "age": (["{Whos} cousin is {X} years old.", "{who} has a friend who is {X}.", "{Whos} dog is {X} years old."],
            ["{Whos} neighbor turned {X} today.", "{who} can count to {X}."]),
    "fear": (["{who} is not afraid of {X}.", "{Whos} cousin is scared of {X}.", "{who} used to fear {X}, but not any more."],
             ["{who} is brave about {X}.", "{Whos} dad is afraid of {X}."]),
    "hobby": (["{who} does not enjoy {X}.", "{Whos} cousin loves {X}.", "{who} tried {X} once, but did not like it."],
              ["{who} is bad at {X}.", "Mom wants {name} to try {X}."]),
    "sibling": (["{Whos} cousin is called {X}.", "{who} has a neighbor named {X}.", "{Whos} {R} has a friend named {X}."],
                ["{who} met a child named {X} at the park.", "{Whos} teacher is called {X}."]),
}
DIARY = {
    "pet": (["I have a pet {A} named {T}.", "My {A} is called {T}."], ["{T} is my {A}."]),
    "color": (["My favorite color is {V}.", "I like {V} best of all the colors."], ["{V} is the color I love most."]),
    "food": (["I like to eat {V}.", "My favorite food is {V}."], ["I could eat {V} every day."]),
    "town": (["I live in {V}.", "My home is in {V}."], ["{V} is the town where I live."]),
    "friend": (["My best friend is {V}.", "{V} and I are best friends."], ["I play with my best friend {V} every day."]),
    "transport": (["I go to school by {V}.", "I take the {V} to school."], ["Each morning I ride to school by {V}."]),
    "toy": (["My favorite toy is {aV}.", "I like to play with my {V} best."], ["I take my {V} everywhere."]),
    "age": (["I am {V} years old.", "I just turned {V}."], ["Now I am {V}."]),
    "fear": (["I am afraid of {V}.", "I am scared of {V}."], ["The thing I fear most is {V}."]),
    "hobby": (["My hobby is {V}.", "I love {V}."], ["In my free time I like {V}."]),
    "sibling": (["I have a {R} named {V}.", "My {R} is called {V}."], ["{V} is my {R}."]),
}
DIARY_TRAPS = {
    "pet": (["My neighbor has {aXA} named {XT}.", "My cousin has {aXA} called {XT}."], ["I once fed {aXA} named {XT}."]),
    "color": (["My bike is {X}.", "My mom likes {X} best."], ["I wore {aX} hat today."]),
    "food": (["I do not like {X}.", "My dad likes {X}."], ["I tried {X} once and did not enjoy it."]),
    "town": (["I was born in {X}.", "My grandma lives in {X}."], ["Last summer I visited {X}."]),
    "friend": (["I sometimes play with {X}.", "I sit next to {X} in class."], ["{X} lives next door to me."]),
    "transport": (["My mom goes to work by {X}.", "My cousin goes to school by {X}."], ["I have never gone anywhere by {X}."]),
    "toy": (["I lost my {X} at the park.", "My cousin has {aX}."], ["I want {aX} for my birthday."]),
    "age": (["My cousin is {X} years old.", "My dog is {X} years old."], ["My neighbor turned {X} today."]),
    "fear": (["I am not afraid of {X}.", "My cousin is scared of {X}."], ["I used to fear {X}, but not any more."]),
    "hobby": (["I do not enjoy {X}.", "My cousin loves {X}."], ["I tried {X} once, but I did not like it."]),
    "sibling": (["My cousin is called {X}.", "I have a neighbor named {X}."], ["My teacher is called {X}."]),
}
NOTE = {
    "pet": (["Pet: {aA} called {T}.", "Pet animal: {A}. Pet name: {T}."], ["Has a pet {A} ({T})."]),
    "color": (["Favorite color: {V}.", "Best-loved color: {V}."], ["Color liked most: {V}."]),
    "food": (["Favorite food: {V}.", "Likes to eat: {V}."], ["Best meal: {V}."]),
    "town": (["Home town: {V}.", "Lives in: {V}."], ["Address: {V}."]),
    "friend": (["Best friend: {V}.", "Closest friend: {V}."], ["Best buddy: {V}."]),
    "transport": (["Goes to school by: {V}.", "Way to school: {V}."], ["School travel: {V}."]),
    "toy": (["Favorite toy: {V}.", "Best toy: {V}."], ["Toy liked most: {V}."]),
    "age": (["Age: {V}.", "Years old: {V}."], ["How old: {V}."]),
    "fear": (["Afraid of: {V}.", "Scared of: {V}."], ["Biggest fear: {V}."]),
    "hobby": (["Hobby: {V}.", "Free time: {V}."], ["Likes to do: {V}."]),
    "sibling": (["{RC}: {V}.", "Name of {R}: {V}."], ["Has a {R} called {V}."]),
}
NOTE_TRAPS = {
    "pet": (["Neighbor's pet: {aXA} called {XT}."], ["Cousin's pet: {aXA} called {XT}."]),
    "color": (["Bike color: {X}."], ["Mom's favorite color: {X}."]),
    "food": (["Does not like: {X}."], ["Dad's favorite food: {X}."]),
    "town": (["Born in: {X}."], ["Grandma lives in: {X}."]),
    "friend": (["Sits next to: {X}."], ["Neighbor: {X}."]),
    "transport": (["Mom goes to work by: {X}."], ["Cousin goes to school by: {X}."]),
    "toy": (["Lost toy: {X}."], ["Wants for birthday: {X}."]),
    "age": (["Cousin's age: {X}."], ["Dog's age: {X}."]),
    "fear": (["Not afraid of: {X}."], ["Cousin is scared of: {X}."]),
    "hobby": (["Does not enjoy: {X}."], ["Cousin's hobby: {X}."]),
    "sibling": (["Cousin: {X}."], ["Teacher: {X}."]),
}
INTROS = {
    "card": (["{N} is a child.", "This is {N}.", "Here are some facts about {N}."], ["Meet {N}."]),
    "story": (["Once upon a time, there was a {kid} named {N}.", "{N} woke up early one morning.",
               "One sunny day, {N} went outside to play."],
              ["There once was a happy {kid} called {N}.", "{N} smiled as the school day began."]),
    "diary": (["My name is {N}.", "Hi, I am {N}."], ["I am {N}, and this is my diary."]),
    "note": (["Name: {N}.", "Child: {N}."], ["Student: {N}."]),
}
STORY_FILLER = (["The sun was warm and the birds were singing.", "It was a quiet day.", "Then it started to rain a little.",
                 "Everyone had a lot of fun.", "The day was long but happy."],
                ["The wind blew softly through the trees.", "Later, the sky turned dark and the stars came out."])
STYLES = ["card", "story", "diary", "note"]


def a_an(word):
    return ("an " if word[0].lower() in "aeiou" else "a ") + word


def pick(pair, split, rng):
    """Training forms for train/dev, test-only forms for test."""
    return rng.choice(pair[1] if split == "test" else pair[0])


def make_person(name, gender, split, new_values, rng, first_pool, everyone):
    """Random facts. new_values=True: answer words come from the test-only lists."""
    vals = {k: rng.choice(v[1] if new_values else v[0]) for k, v in VALUES.items()}
    first = name.split()[0]
    vals["friend"] = rng.choice([o for o in everyone if o != name])
    vals["sibling"] = rng.choice([f for f in first_pool if f != first])
    vals["relation"] = rng.choice(["sister", "brother"])
    vals["gender"] = gender
    vals["name"] = name
    vals["new_values"] = new_values
    return vals


def trap_value(person, group, rng, first_pool, everyone):
    """A wrong word of the same kind (never the person's own)."""
    if group == "friend":
        return rng.choice([o for o in everyone if o not in (person["name"], person["friend"])])
    if group == "sibling":
        return rng.choice([f for f in first_pool if f not in (person["name"].split()[0], person["sibling"])])
    if group == "pet":
        pool = VALUES["animal"][1 if person["new_values"] else 0]
        tpool = VALUES["pet"][1 if person["new_values"] else 0]
        return (rng.choice([a for a in pool if a != person["animal"]]), rng.choice([t for t in tpool if t != person["pet"]]))
    pool = VALUES[group][1 if person["new_values"] else 0]
    return rng.choice([v for v in pool if v != person[group]])


def render(person, split, rng, first_pool, everyone, style=None, extra_trap_names=()):
    """One passage about one person. Returns (text, style, mentioned groups)."""
    style = style or rng.choice(STYLES)
    she = person["gender"] == "f"
    full, first = person["name"], person["name"].split()[0]
    base = {"N": full, "kid": "girl" if she else "boy", "pos": "her" if she else "his", "sub": "she" if she else "he",
            "obj": "her" if she else "him", "R": person["relation"], "RC": person["relation"].capitalize()}

    def ctx(**more):
        ref = rng.choices(["full", "first", "pron"], weights=[0.35, 0.35, 0.3])[0]
        c = dict(base)
        if ref == "pron":
            c.update(who="She" if she else "He", who_=base["sub"], Whos="Her" if she else "His")
        else:
            nm = full if ref == "full" else first
            c.update(who=nm, who_=nm, Whos=nm + "'s")
        c["name"] = rng.choice([full, first])
        c.update(more)
        return c

    def fill(tpl, c):
        s = tpl.format(**c)
        return s[0].upper() + s[1:]

    facts_t, traps_t = {"card": (THIRD, THIRD_TRAPS), "story": (THIRD, THIRD_TRAPS),
                        "diary": (DIARY, DIARY_TRAPS), "note": (NOTE, NOTE_TRAPS)}[style]

    n_facts = rng.randint(3, 4)
    mentioned = rng.sample(GROUPS, n_facts)
    sentences = []
    for g in mentioned:
        c = ctx()
        if g == "pet":
            c.update(A=person["animal"], aA=a_an(person["animal"]), T=person["pet"])
        else:
            c.update(V=person[g], aV=a_an(person[g]) if g not in ("friend", "sibling") else person[g])
        sentences.append(fill(pick(facts_t[g], split, rng), c))
    # traps: most mentioned facts get one; some facts that are NOT mentioned get one too
    trap_groups = [g for g in mentioned if rng.random() < 0.9]
    trap_groups += [g for g in mentioned if rng.random() < 0.35]           # sometimes two traps
    trap_groups += [g for g in GROUPS if g not in mentioned and rng.random() < 0.3]
    for g in trap_groups:
        x = trap_value(person, g, rng, first_pool, everyone)
        c = ctx()
        if g == "pet":
            c.update(XA=x[0], aXA=a_an(x[0]), XT=x[1])
        else:
            c.update(X=x, aX=a_an(x) if g not in ("friend", "sibling") else x)
        sentences.append(fill(pick(traps_t[g], split, rng), c))
    for other in extra_trap_names:                                # this passage mentions another (asked) person
        c = ctx(X=other)
        sentences.append(fill(pick(traps_t["friend"], split, rng), c))
    rng.shuffle(sentences)
    if style == "story" and rng.random() < 0.7:
        sentences.insert(rng.randint(1, len(sentences)), pick(STORY_FILLER, split, rng))
    intro = fill(pick(INTROS[style], split, rng), dict(base))
    return " ".join([intro] + sentences), style, mentioned


def main():
    parser = argparse.ArgumentParser(description="Make RAG data v2 (shortcut-proof)")
    parser.add_argument("--out", default="output/rag_v2")
    parser.add_argument("--train_people", type=int, default=4000)
    parser.add_argument("--dev_people", type=int, default=300)
    parser.add_argument("--test_people", type=int, default=400)
    parser.add_argument("--questions_per_passage", type=int, default=3)
    parser.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    if out.exists() and any(out.iterdir()):                       # KEEP OLD RUNS: never overwrite
        sys.exit(f"{out} already exists. Use a new --out folder (old data is never overwritten).")
    out.mkdir(parents=True, exist_ok=True)

    tok = None
    tok_path = root / args.tokenizer
    if tok_path.exists():
        from src.tokenizer.loading import load_tokenizer
        tok = load_tokenizer(str(tok_path))
    from src.rag.prompt import format_rag_prompt

    rng = random.Random(args.seed)
    assert not set(TRAIN_FIRST) & set(TEST_FIRST) and not set(TRAIN_LAST) & set(TEST_LAST)
    train_names = [f"{f} {l}" for f in TRAIN_FIRST for l in TRAIN_LAST]
    test_names = [f"{f} {l}" for f in TEST_FIRST for l in TEST_LAST]
    rng.shuffle(train_names)
    rng.shuffle(test_names)
    split_names = {"train": train_names[:args.train_people],
                   "dev": train_names[args.train_people:args.train_people + args.dev_people],
                   "test": test_names[:args.test_people]}
    first_pools = {"train": TRAIN_FIRST, "dev": TRAIN_FIRST, "test": TEST_FIRST}

    summary = {}
    for split, names in split_names.items():
        first_pool = first_pools[split]
        people = {}
        for i, n in enumerate(names):
            new_vals = split == "test" and i % 2 == 1                 # half the test people: unseen answer words
            people[n] = make_person(n, rng.choice("fm"), split, new_vals, rng, first_pool, names)
        by_first, by_last = {}, {}
        for n in names:
            f, l = n.split()
            by_first.setdefault(f, []).append(n)
            by_last.setdefault(l, []).append(n)

        passages = []                                               # {"id", "person", "style", "text"}
        renders = {}                                                # person -> [(pid, mentioned)]

        def add_passage(person_name, **kw):
            text, style, mentioned = render(people[person_name], split, rng, first_pool, names, **kw)
            pid = len(passages)
            passages.append({"id": pid, "person": person_name, "style": style, "text": text})
            return pid, mentioned

        for n in names:                                             # two passages per person, two different styles
            s1, s2 = rng.sample(STYLES, 2)
            renders[n] = [add_passage(n, style=s1), add_passage(n, style=s2)]

        def look_alikes(n, k):
            f, l = n.split()
            pool = [o for o in sorted(set(by_first[f] + by_last[l])) if o != n]     # sorted: same data every run
            if len(pool) < k:
                pool += rng.sample([o for o in names if o != n and o not in pool], k - len(pool))
            return rng.sample(pool, k)

        rows = []
        skipped = 0
        for n in names:
            p = people[n]
            for pid, mentioned in renders[n]:
                for _ in range(args.questions_per_passage):
                    case = rng.choices(["answer", "fact_missing", "person_missing"], weights=[0.8, 0.1, 0.1])[0]
                    relation = p["relation"]
                    if case == "answer":
                        group = rng.choice(mentioned)
                        kind = rng.choice(["animal", "pet"]) if group == "pet" else group
                        answer = p[kind]
                    elif case == "fact_missing":
                        options = [g for g in GROUPS if g not in mentioned]
                        if "sibling" in mentioned:
                            options.append("sibling_wrong_relation")
                        group = rng.choice(options)
                        if group == "sibling_wrong_relation":
                            group, relation = "sibling", ("brother" if p["relation"] == "sister" else "sister")
                        else:
                            relation = rng.choice(["sister", "brother"])
                        kind = rng.choice(["animal", "pet"]) if group == "pet" else group
                        answer = NOT_IN_TEXT
                    else:
                        kind = rng.choice(KINDS)
                        relation = rng.choice(["sister", "brother"])
                        answer = NOT_IN_TEXT

                    forms = QUESTIONS[kind][1 if split == "test" else 0]
                    form_i = rng.randrange(len(forms))
                    question = forms[form_i].format(N=n, R=relation)
                    q_form = f"{kind}:{'test' if split == 'test' else 'train'}:{form_i}"

                    for _attempt in range(8):                       # pick wrong passages until the prompt fits
                        ctx = []                                    # (passage id or None if new, text, person, style)
                        for o in look_alikes(n, 3 if case == "person_missing" else 2):
                            if rng.random() < 0.4:                  # a wrong passage that names the asked person
                                text, style, _ = render(people[o], split, rng, first_pool, names, extra_trap_names=[n])
                                ctx.append((None, text, o, style))
                            else:
                                i = rng.choice(renders[o])[0]
                                ctx.append((i, passages[i]["text"], o, passages[i]["style"]))
                        if case == "person_missing":
                            gold = -1
                        else:
                            gold = rng.randrange(3)
                            ctx.insert(gold, (pid, passages[pid]["text"], n, passages[pid]["style"]))
                        if tok is None:
                            break
                        prompt = format_rag_prompt(question, [c[1] for c in ctx])
                        # BOS + prompt + room for 16 answer tokens <= max_seq_len (same rule as src/rag/prompt.py)
                        if 1 + len(tok.encode(prompt, add_special_tokens=False)) + 16 <= args.max_seq_len:
                            break
                    else:
                        skipped += 1
                        continue
                    ctx_ids = []
                    for i, text, o, style in ctx:
                        if i is None:
                            i = len(passages)
                            passages.append({"id": i, "person": o, "style": style, "text": text})
                        ctx_ids.append(i)
                    rows.append({"id": len(rows), "question": question, "answer": answer, "passage_ids": ctx_ids,
                                 "gold": gold, "kind": kind, "case": case, "q_form": q_form,
                                 "new_values": p["new_values"]})
        rng.shuffle(rows)
        for i, r in enumerate(rows):
            r["id"] = i

        with open(out / f"people_{split}.jsonl", "w", encoding="utf-8") as f:
            for n in names:
                f.write(json.dumps(people[n]) + "\n")
        with open(out / f"passages_{split}.jsonl", "w", encoding="utf-8") as f:
            for ps in passages:
                f.write(json.dumps(ps) + "\n")
        (out / f"corpus_{split}.txt").write_text("\n\n".join(ps["text"] for ps in passages), encoding="utf-8")
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summary[split] = {"people": len(names), "passages": len(passages), "questions": len(rows),
                          "skipped_too_long": skipped,
                          "cases": dict(Counter(r["case"] for r in rows)),
                          "gold_position": dict(sorted(Counter(r["gold"] for r in rows).items()))}
        print(f"{split}: {summary[split]}", flush=True)

    # shortcut checks -> DATA_LABEL.txt
    from check_rag_data_v2 import run_checks
    checks_text = run_checks(out)
    label = [
        "RAG DATA v2  (made by scripts\\make_rag_data_v2.py, seed %d)" % args.seed,
        "=" * 70,
        "Made-up children with random facts, written so that guessing and position shortcuts do not work.",
        "Built after the RAG audit (runs\\rag_audit\\) showed the v1 model only copied from passage 1.",
        "",
        "Every question comes with 3 passages: the right one at a random place (or none), the others about",
        "look-alike people (same first or last name). Answer = the exact words from the passage, or",
        f"\"{NOT_IN_TEXT}\" when the passages do not say it.",
        "",
        "Splits:",
        "  train  training forms, training names, training answer words",
        "  dev    NEW people, training forms (use it to choose a model, never the test set)",
        "  test   NEW names, ONLY sentence forms and question wordings never used in training,",
        "         half the people with answer words never used in training (field new_values)",
        "",
    ]
    for split, s in summary.items():
        label.append(f"  {split:<5} {s['people']} people, {s['passages']} passages, {s['questions']} questions, "
                     f"cases {s['cases']}, right passage at {s['gold_position']} (-1 = none)")
    label += ["", checks_text,
              "Training on it (not done yet): stored passages, no BM25 needed; loss only on the answer.",
              "Nothing old was changed. This folder must never be overwritten; make new data in a new folder."]
    (out / "DATA_LABEL.txt").write_text("\n".join(label) + "\n", encoding="utf-8")
    print("\n".join(label))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
