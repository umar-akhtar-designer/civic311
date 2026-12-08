"""
Explicit domain lexicon for Cupertino 311.

TF-IDF memorises wording: change "pothole" to "hole in the road" and a pure
n-gram model collapses. Real 311 systems therefore combine learned n-gram
weights with an explicit gazetteer of civic vocabulary. This module is that
gazetteer - hand-written from how the categories are described in Cupertino's
service catalogue, not fitted to the test set.

Each phrase votes for one category. At train time these votes become 10 extra
dense features alongside TF-IDF, so the linear model learns how much to trust
the lexicon versus the surrounding words.
"""

import re

from scipy import sparse

LEXICON = {
    "pothole_street": [
        "pothole", "pot hole", "asphalt", "pavement", "road surface", "road damage",
        "cracked road", "sinkhole", "manhole", "speed bump", "repave", "tarmac",
        "road is", "the road", "lane is uneven", "chunk of asphalt", "gravel",
        "buckling", "trench", "roadway", "shoulder of the road",
    ],
    "sidewalk_hazard": [
        "sidewalk", "curb", "kerb", "trip hazard", "trip", "uneven pavement",
        "curb ramp", "wheelchair", "crosswalk ramp", "lifted by tree roots",
        "walkway", "pedestrian path", "stroller", "cracked concrete", "loose bricks",
        "exposed rebar", "concrete panel", "heel", "tripping", "path is",
    ],
    "streetlight": [
        "streetlight", "street light", "light is out", "lamp", "lamppost", "bulb",
        "light pole", "lights are out", "no lighting", "dark at night", "flicker",
        "flickering", "light fixture", "streetlamp", "pole light", "blackout",
        "light works", "light has not worked", "light stays on",
    ],
    "tree_vegetation": [
        "tree", "branch", "branches", "limb", "trunk", "eucalyptus", "palm frond",
        "overgrown", "shrub", "bush", "hedge", "vegetation", "stump", "fronds",
        "tree roots", "root", "dead tree", "fallen tree", "tree is down", "canopy",
        "trimming", "median planter",
    ],
    "graffiti": [
        "graffiti", "tagging", "tagged", "spray paint", "spray painted", "vandal",
        "vandalism", "vandals", "painted over", "marker", "etched", "defaced",
        "scrawled", "wall art", "gang",
    ],
    "illegal_dumping": [
        "dumping", "dumped", "illegal dump", "trash", "garbage", "litter", "rubbish",
        "overflowing", "bin", "dumpster", "mattress", "couch", "old furniture",
        "shopping cart", "construction debris", "yard waste", "tires", "refrigerator",
        "pile of", "bags of", "donation bin", "junk",
    ],
    "water_drain": [
        "water", "leak", "leaking", "pipe", "storm drain", "drain", "flood",
        "flooding", "flooded", "gushing", "burst", "hydrant", "sprinkler",
        "irrigation", "sewage", "sewer", "creek", "runoff", "standing water",
        "puddle", "water meter", "backed up", "overflowing with water", "mosquitoes",
    ],
    "traffic_sign": [
        "stop sign", "speed limit", "speed", "speeding", "crosswalk", "cross walk",
        "traffic light", "traffic signal", "pedestrian signal", "sign", "signage",
        "school zone", "beacon", "yield sign", "turn arrow", "street name sign",
        "bike lane", "no parking", "handicap parking", "mph", "drivers",
    ],
    "park_facility": [
        "playground", "swing", "slide", "park", "bench", "picnic", "restroom",
        "bathroom", "drinking fountain", "basketball", "tennis", "splash pad",
        "dog park", "trail", "field", "bleachers", "hoop", "play structure",
        "equipment", "sports field", "shade",
    ],
    "abandoned_vehicle": [
        "abandoned", "vehicle", "car", "van", "truck", "rv", "sedan", "parked",
        "flat tires", "expired tags", "no plates", "license plate", "tow",
        "not moved", "without moving", "stripped", "for sale sign", "trailer",
        "parking lot", "fire lane",
    ],
}

CATS = list(LEXICON)
_PATTERNS = {
    cat: [re.compile(r"\b" + re.escape(p) + r"\b") for p in phrases]
    for cat, phrases in LEXICON.items()
}


class LexiconFeatures:
    """Counts lexicon hits per category -> dense (n_samples, n_categories)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for text in X:
            t = str(text).lower()
            out.append([sum(1 for p in _PATTERNS[c] if p.search(t)) for c in CATS])
        return sparse.csr_matrix(out, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return [f"lex_{c}" for c in CATS]
