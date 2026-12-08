"""
Synthetic-but-realistic 311 report corpus for Cupertino.

Why synthetic? Cupertino's live 311 feed is not published as a bulk text
dataset, and scraping resident reports would raise privacy concerns for a
student project. So we hand-wrote 260 report *templates* modelled on the
phrasing residents actually use (terse, informal, sometimes panicked), then
filled them with real Cupertino streets and landmarks.

The important methodological choice: the train/test split is GROUPED BY
TEMPLATE. A template seen in training never appears, in any surface form, in
the test set. That stops the model from "recognising" a template it memorised
and makes the reported accuracy an honest estimate of generalisation to new
phrasing.

Templates beginning with "!! " are labelled urgent (immediate safety risk).
"""

import csv
import random
from pathlib import Path

from schema import CATEGORIES

STREETS = [
    "De Anza Blvd", "Stevens Creek Blvd", "Bollinger Rd", "Foothill Blvd",
    "Homestead Rd", "Wolf Rd", "McClellan Rd", "Prospect Rd", "Stelling Rd",
    "Miller Ave", "Bandley Dr", "Rodrigues Ave", "Portal Ave", "Vallco Pkwy",
    "Pruneridge Ave", "Bubb Rd", "Stern Ave", "Tantau Ave", "Beraldo Way",
    "Doyle Rd", "Rainbow Dr", "Fremont Ave", "Kaiser Dr", "Calle De Barcelona",
]

LANDMARKS = [
    "Monta Vista High School", "Cupertino Library", "Memorial Park",
    "the Quinlan Community Center", "the Cupertino Senior Center",
    "Blackberry Farm", "the Target on Stevens Creek", "Main Street Cupertino",
    "Creekside Park", "Wilson Park", "Homestead High School",
    "the Cupertino Civic Center", "De Anza College", "Jollyman Park",
    "the Cupertino Sports Center", "Varian Park", "Meyerholz Elementary",
]

ITEMS = [
    "a mattress", "a couch", "construction debris", "bags of trash",
    "a broken TV", "old tires", "yard waste", "a shopping cart", "furniture",
    "cardboard boxes", "a refrigerator", "paint cans", "a toilet",
]

WHEN = [
    "this morning", "last night", "yesterday", "around 7am", "this weekend",
    "during the storm last week", "on my way to work today", "two days ago",
    "since Monday", "after the game", "before school today",
]

NUMBERS = ["two", "three", "four", "five", "six", "several", "a couple of"]

# --------------------------------------------------------------------------
# Templates. "!! " prefix = urgent.
# --------------------------------------------------------------------------
TEMPLATES = {
"pothole_street": [
"There is a large pothole on {street} near {cross}.",
"!! Huge pothole on {street} just past {landmark}, my tire hit it {when}.",
"The road on {street} is crumbling badly between {cross} and {street2}.",
"!! Deep pothole in the right lane of {street}, cars are swerving into oncoming traffic.",
"Can someone fix the potholes on {street}? There are {n} of them and they keep getting bigger.",
"Asphalt is cracked and sinking on {street} by the bus stop.",
"Manhole cover is loose and clanking on {street}, cars drive over it all day.",
"The pavement on {street} has a big dip that fills with water when it rains.",
"Reporting road damage on {street}. A chunk of asphalt is missing near {landmark}.",
"!! A speed bump on {street} is broken and has exposed bolts.",
"!! There is a sinkhole starting on {street} next to {landmark}.",
"!! A pothole on {street} is so deep it scraped the bottom of my car {when}.",
"The road edge on {street} is crumbling into the bike lane.",
"Please repair the cracked asphalt on {street} before someone gets hurt.",
"!! Hitting the pothole on {street} bent my rim, this is a real safety issue.",
"The street surface on {street} near {cross} is full of loose gravel and holes.",
"A large pothole sits in the crosswalk at {cross}, pedestrians are stepping around it.",
"A utility trench on {street} was never repaved properly and has sunk.",
"The road is buckling on {street} because of the heat.",
"There is a hole in the road on {street} about the size of a basketball.",
"!! Pavement is crumbling along {street} and debris is flying up and hitting cars.",
"!! The bike lane on {street} has a pothole that could throw a cyclist.",
"Road damage near {landmark} on {street}, the whole lane is uneven.",
"Can you patch the pothole outside my house on {street}?",
"Several potholes on {street} have been there since {when}.",
"The asphalt is peeling up on {street} near {cross}.",
"Broken pavement on {street} is collecting water and growing moss.",
"!! A car bottomed out on the pothole at {cross} {when}, it needs a cone.",
],
"sidewalk_hazard": [
"The sidewalk on {street} is lifted by tree roots and someone will trip.",
"A section of sidewalk near {landmark} is cracked and uneven.",
"!! The curb ramp at {cross} is broken, a wheelchair user cannot get up.",
"Loose bricks on the sidewalk on {street} near {landmark}.",
"Sidewalk is blocked by overgrown bushes on {street}, people walk in the street.",
"There is a raised lip in the pavement on {street} about {n} inches high.",
"!! My mother tripped on the broken sidewalk on {street} {when}.",
"The sidewalk on {street} has a hole where the utility cover is missing.",
"!! Tree roots pushed up the concrete on {street}, kids walking to school trip there.",
"The curb at {cross} is crumbling into the gutter.",
"Sidewalk near {landmark} is flooded and muddy, pedestrians cannot pass.",
"!! Broken glass is on the sidewalk on {street}, dogs are stepping on it.",
"The sidewalk is sinking near the storm drain on {street}.",
"The handrail on the pedestrian ramp at {cross} is loose.",
"A sidewalk panel on {street} is completely broken and wobbles when you step on it.",
"People in wheelchairs cannot use the sidewalk on {street} because of the damage.",
"A metal plate covering a hole in the sidewalk on {street} slides around.",
"The sidewalk is narrow and cracked on {street}, strollers barely fit.",
"The curb is broken at the corner of {street} and {street2}.",
"!! Uneven sidewalk at {landmark} caused a jogger to fall {when}.",
"The sidewalk on {street} has a deep gap between panels, my shoe got caught.",
"!! Construction left the sidewalk on {street} unfinished with exposed rebar.",
"Pavement on the walkway to {landmark} is crumbling.",
"The crosswalk ramp at {street} is steep and cracked.",
"!! Sidewalk is heaving on {street} near the school, kids trip every day.",
"Broken curb and loose concrete on {street} in front of the apartments.",
"A section of the path at {landmark} has no pavement left.",
"!! The sidewalk on {street} caved in over a utility vault.",
],
"streetlight": [
"The streetlight at {cross} has been out for {n} weeks.",
"The light on {street} near {landmark} flickers all night.",
"!! It is completely dark on {street} after sunset, none of the streetlights work.",
"!! The streetlight pole on {street} is leaning and looks unstable.",
"The light is out at the corner of {street} and {street2}, hard to see pedestrians.",
"The lamp on {street} is on during the day and off at night.",
"One streetlight on {street} has a broken glass cover.",
"The light outside {landmark} is out, the parking lot is pitch black.",
"The streetlight near the bus stop on {street} stopped working {when}.",
"!! Someone hit the streetlight on {street} and now it is dark.",
"The streetlight at {landmark} is buzzing and flickering.",
"The path from {landmark} to {street} has no working lights.",
"The streetlight on {street} is out again, it was fixed last month.",
"!! The pole light at {cross} is burned out, the crosswalk is invisible at night.",
"The streetlight by the park entrance on {street} is not working.",
"Two streetlights in a row are out on {street}.",
"!! The streetlight fixture is hanging loose on {street} after the wind.",
"The light on the corner by {landmark} is dim and orange.",
"The streetlight on {street} turns off and on randomly.",
"The alley behind {landmark} has no lighting at all.",
"The bulb is out in the street lamp on {street} by {landmark}.",
"!! It is unsafe to walk on {street} at night because the lights are out.",
"!! The streetlight pole at {cross} has a door hanging open with wires exposed.",
"The street light on {street} has not worked since {when}.",
"Requesting a repair for the dark streetlight on {street} near house {n}.",
"The streetlight in front of {landmark} stays on all night and shines into windows.",
"Half the street lights on {street} are dead, it is a blackout on that block.",
],
"tree_vegetation": [
"!! A large branch fell across {street} near {landmark} and is blocking a lane.",
"!! A tree on {street} is leaning over the road and looks like it will fall.",
"Overgrown branches on {street} are hitting the school bus.",
"!! A eucalyptus branch came down on {street} {when}, please clear it.",
"The tree root is lifting the sidewalk and cracking the curb on {street}.",
"!! A dead tree on {street} near {landmark} has a hollow trunk.",
"Palm fronds are dropping on cars parked on {street}.",
"Branches are blocking the stop sign at {cross}.",
"!! A tree is down on the sidewalk on {street}, people have to walk in the street.",
"Tree limbs are hanging into the bike lane on {street}.",
"!! A tree on city property at {landmark} has a split trunk after the storm.",
"!! A fallen tree is blocking the driveway at {landmark}.",
"!! Overgrown vegetation is blocking visibility at the intersection of {street} and {street2}.",
"!! A branch is caught on power lines near {landmark} and hanging over the street.",
"A dry tree on {street} is dropping large branches every time the wind blows.",
"The tree is growing into the streetlight on {street}.",
"Shrubs on the median of {street} are so tall drivers cannot see pedestrians.",
"The stump from a removed tree on {street} is a tripping hazard.",
"!! A tree fell on a parked car on {street} {when}.",
"A wasp nest is in the tree over the playground at {landmark}.",
"Dead branches are overhanging the sidewalk on {street}, one fell {when}.",
"The city tree in front of {landmark} needs trimming, it blocks the walkway.",
"The tree is blocking the street sign on {street}.",
"!! A large tree branch is hanging low over the road on {street}, trucks are hitting it.",
"Tree roots are breaking up the pavement on {street}.",
"!! A fallen palm tree is blocking the alley behind {landmark}.",
"A branch snapped off and is dangling over {street} near {landmark}.",
],
"graffiti": [
"Someone tagged the wall at {landmark} with spray paint.",
"Graffiti is on the bus shelter on {street}.",
"Graffiti is on the utility box at {cross}.",
"Vandals spray painted the playground equipment at {landmark}.",
"Tagging on the bridge over {street} near {landmark}.",
"Graffiti appeared on the fence on {street} {when}.",
"Someone wrote on the restroom wall at {landmark}.",
"The sign at {landmark} has been covered in graffiti.",
"Offensive graffiti is on the wall of the parking garage on {street}.",
"Graffiti is on the trash cans at {landmark}.",
"Spray paint is on the storefront windows on {street}.",
"!! Gang tagging on the wall near {landmark}, please remove it quickly.",
"Someone etched graffiti into the glass at the bus stop on {street}.",
"New graffiti is on the sound wall along {street}.",
"Paint is on the city building at {landmark}.",
"Graffiti is on the pedestrian tunnel at {cross}.",
"The mural at {landmark} was vandalized with paint.",
"Graffiti keeps appearing on the wall on {street}, can you paint over it?",
"Someone tagged the benches at {landmark}.",
"Graffiti is on the street sign at {cross}.",
"Marker writing is all over the picnic tables at {landmark}.",
"Spray paint is on the retaining wall on {street}.",
"Graffiti is on the electrical box by {landmark}.",
"Vandalism at the park bathroom at {landmark}, the door is also broken.",
"Someone painted over the no parking sign on {street}.",
"Graffiti is on the back of the stop sign at {cross}.",
"Tagging on the apartment wall on {street}, it has been there for {n} days.",
],
"illegal_dumping": [
"Someone dumped {item} on the side of {street} near {landmark}.",
"The trash can at {landmark} is overflowing and trash is blowing everywhere.",
"People are dumping {item} in the alley behind {street}.",
"There are {item} and {item2} dumped at the end of {street}.",
"Bags of garbage are piling up at the park entrance on {street}.",
"A shopping cart full of trash was left on {street}.",
"Illegal dumping on the vacant lot at {street}, someone left {item}.",
"The dumpster behind {landmark} is overflowing and attracting rats.",
"Someone left {item} next to the donation bin at {landmark}.",
"Trash is scattered along {street} after the garbage truck came by.",
"There is a pile of {item} on the sidewalk on {street}.",
"!! Dumping happens regularly at the dead end of {street}, now there is {item}.",
"The public bin at {landmark} is broken and garbage is all over the ground.",
"Someone dumped {item} in the creek near {landmark}.",
"Overflowing bins at {landmark}, trash is blowing into the street.",
"A pickup truck dumped {item} on the corner of {street} and {street2} {when}.",
"!! There is {item} blocking the walkway near {landmark}.",
"Litter is all over the lot at {street}, looks like someone cleaned out a garage.",
"Trash bags are stacked next to the recycle bin at {landmark}.",
"Someone is dumping construction material on {street} again.",
"Old furniture was left on the curb on {street} and nobody is moving it.",
"!! The bins behind {landmark} are always overflowing and rats are getting into them.",
"Garbage from the apartments is spilling onto the sidewalk on {street}.",
"There is {item} dumped in the parking lot at {landmark}.",
"A pile of {item} has been sitting on {street} for a week.",
"Someone threw {item} into the bushes at {landmark}.",
"Trash is dumped along the trail at {landmark}, it smells.",
],
"water_drain": [
"!! Water is gushing from a broken pipe on {street} near {landmark}.",
"!! The storm drain at {cross} is clogged and the street is flooding.",
"!! There is a water leak coming up through the sidewalk on {street}.",
"A fire hydrant is leaking on {street}.",
"Sewage smell and standing water near the drain on {street}.",
"!! The storm drain on {street} is backed up, water is rising over the curb.",
"Water is pooling at {landmark} after every rain and will not drain.",
"A sprinkler at {landmark} has been running for hours and flooding the path.",
"!! A broken irrigation line is spraying water on {street}.",
"Muddy runoff from {landmark} is covering the street on {street}.",
"!! The creek near {landmark} is overflowing and eroding the bank.",
"The water meter box on {street} is full of water and bubbling.",
"!! A sinkhole is forming around the storm drain on {street}.",
"The gutter on {street} is clogged with leaves, water floods the crosswalk.",
"A pipe is leaking under the road on {street}, there is a wet patch that keeps growing.",
"!! The storm drain cover is missing at {cross}, a big open hole with water in it.",
"Water is running down {street} from {landmark} continuously.",
"The fountain at {landmark} is leaking into the walkway.",
"Irrigation is broken on the median of {street}, water is being wasted all day.",
"The drain at {landmark} is plugged and smells like sewage.",
"!! A burst pipe is spraying water near {landmark} {when}.",
"Standing water on {street} has been there for days and is breeding mosquitoes.",
"!! Water is bubbling up from the asphalt on {street}.",
"!! The storm drain grate at {cross} is broken and cars are catching tires in it.",
"Someone left a hose running at {landmark} and the lawn is flooded.",
"Water is seeping out of the curb on {street} and running down the gutter.",
],
"traffic_sign": [
"!! The stop sign at {cross} is missing.",
"Someone knocked over the speed limit sign on {street}.",
"The crosswalk at {cross} needs repainting, drivers cannot see it.",
"!! Cars are speeding on {street} every morning near the school.",
"!! The pedestrian signal at {cross} is not working.",
"The school zone sign on {street} is covered by a tree.",
"A street name sign is missing at the corner of {street} and {street2}.",
"!! Drivers ignore the crosswalk at {landmark}, kids cannot cross safely.",
"!! The flashing beacon at {cross} stopped working.",
"!! There is no crosswalk near {landmark} and pedestrians have to dodge traffic.",
"The yield sign on {street} is bent and facing the wrong way.",
"The speed limit sign is down on {street} after the storm.",
"Cars are using {street} as a cut through and speeding past the park.",
"!! The traffic light at {cross} is stuck on flashing red.",
"The stop sign at {cross} is hidden behind a bush.",
"The bike lane markings on {street} are completely worn off.",
"Please add a crosswalk at {landmark}, kids cross there every day.",
"The handicap parking sign at {landmark} is missing.",
"Someone stole the stop sign at {cross} {when}.",
"The traffic signal at {cross} skips the left turn arrow.",
"The 25 mph sign on {street} is faded and unreadable.",
"!! Cars are parked in the crosswalk at {landmark} during pickup.",
"The arrow sign for the turn lane at {cross} is knocked down.",
"!! Pedestrians have no safe crossing at {landmark}, cars do not stop.",
"The no parking sign on {street} was hit and is leaning.",
"Requesting a speed study on {street}, cars fly through here at 45 mph.",
"The sign for the crosswalk at {cross} is faded and drivers do not slow down.",
],
"park_facility": [
"!! The swing at {landmark} is broken.",
"!! The playground equipment at {landmark} has a sharp edge.",
"The bathroom at {landmark} is locked and dirty.",
"A bench at {landmark} is broken and has splinters.",
"The drinking fountain at {landmark} does not work.",
"Someone broke the slide at {landmark}.",
"The basketball hoop at {landmark} has no net and the rim is bent.",
"The sprinklers at {landmark} are watering the playground, it is a mud pit.",
"A picnic table at {landmark} is missing planks.",
"The tennis court lights at {landmark} are out.",
"!! There is broken glass on the playground at {landmark}.",
"!! The gate at {landmark} is broken and does not latch, kids can get out.",
"The restroom at {landmark} has no soap and the door will not lock.",
"!! The play structure at {landmark} is missing a bolt and wobbles.",
"The dog park at {landmark} has a hole in the fence.",
"!! The trail at {landmark} is washed out and unsafe.",
"!! A branch fell on the playground at {landmark}.",
"The splash pad at {landmark} is not turning on.",
"The field at {landmark} is full of holes and gopher mounds.",
"Someone damaged the equipment at {landmark} {when}.",
"There is no shade at the playground at {landmark}, the equipment is too hot to touch.",
"The trash cans at {landmark} are overflowing near the playground.",
"The portable toilet at {landmark} is tipped over.",
"!! The bleachers at {landmark} have a broken railing.",
"The lights on the sports field at {landmark} stay on all night.",
"!! The playground surface at {landmark} is peeling and has exposed concrete.",
"The water fountain at {landmark} is leaking all over the path.",
],
"abandoned_vehicle": [
"A car has been parked on {street} for {n} weeks without moving.",
"There is an abandoned vehicle with expired tags on {street}.",
"A van with flat tires is sitting on {street} near {landmark}.",
"Someone left a car on the side of {street}, the windows are smashed.",
"An RV has been parked on {street} for over a month.",
"A car is blocking the driveway on {street} and nobody knows whose it is.",
"!! An abandoned truck on {street} is leaking oil.",
"The same car has been on {street} since {when}, registration is expired.",
"A car with no plates is parked in front of {landmark}.",
"There is a vehicle on {street} that looks stripped, it has been there for weeks.",
"Someone dumped a car in the parking lot at {landmark}.",
"An old sedan on {street} is covered in dust and has flat tires.",
"!! A vehicle is abandoned on the shoulder of {street}, it is a hazard at night.",
"A car has been sitting in front of my house on {street} for {n} days.",
"There is a trailer parked illegally on {street}.",
"!! An abandoned car is blocking the bike lane on {street}.",
"A car with broken windows has been on {street} since {when}.",
"!! Someone left a vehicle in the fire lane at {landmark}.",
"The car on {street} has a for sale sign and has not moved in weeks.",
"A wrecked car is sitting on {street} near the corner.",
"A vehicle with no license plate is parked at {landmark} overnight.",
"An abandoned car is taking up two spots at {landmark}.",
"There is an old van on {street} that people seem to be living in.",
"A car appears to have been left on {street} after an accident.",
"Abandoned vehicle on {street} is getting stripped for parts.",
"Please tow the car that has been abandoned on {street} since {when}.",
"A truck with no bed and no plates has been parked on {street} for {n} weeks.",
],
}


def _typo(rng: random.Random, text: str) -> str:
    """Inject one small, human-like error."""
    words = text.split()
    if len(words) < 4:
        return text
    i = rng.randrange(len(words))
    w = words[i]
    kind = rng.random()
    if kind < 0.4 and len(w) > 4:
        j = rng.randrange(1, len(w) - 1)
        w = w[:j] + w[j + 1:]
    elif kind < 0.7 and len(w) > 3:
        j = rng.randrange(len(w) - 1)
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    else:
        w = w.lower()
    words[i] = w
    return " ".join(words)


def _fill(rng, template):
    street = rng.choice(STREETS)
    other = rng.choice([s for s in STREETS if s != street])
    landmark = rng.choice(LANDMARKS)
    item = rng.choice(ITEMS)
    item2 = rng.choice([i for i in ITEMS if i != item])
    text = (
        template.replace("{street2}", other)
        .replace("{street}", street)
        .replace("{cross}", f"{street} and {other}")
        .replace("{landmark}", landmark)
        .replace("{item2}", item2)
        .replace("{item}", item)
        .replace("{n}", rng.choice(NUMBERS))
        .replace("{when}", rng.choice(WHEN))
    )
    return text


def build(seed: int = 7, per_template=(6, 10), out: Path | None = None):
    rng = random.Random(seed)
    rows = []
    rid = 0
    for cat in CATEGORIES:
        for t_idx, raw in enumerate(TEMPLATES[cat]):
            urgent = raw.startswith("!! ")
            template = raw[3:] if urgent else raw
            template_id = f"{cat}-{t_idx:02d}"
            k = rng.randint(*per_template)
            for _ in range(k):
                text = _fill(rng, template)
                if rng.random() < 0.30:
                    text = _typo(rng, text)
                if rng.random() < 0.10:
                    text = rng.choice(["Hi, ", "Hello, ", "URGENT: ", "Quick report: "]) + text
                if rng.random() < 0.12:
                    text = text + rng.choice([" Thanks.", " Please help.", " This is a hazard.", ""])
                if rng.random() < 0.05:
                    text = text.lower()
                rows.append({
                    "id": f"r{rid:05d}",
                    "text": text.strip(),
                    "category": cat,
                    "urgency": "urgent" if urgent else "routine",
                    "template_id": template_id,
                })
                rid += 1

    # Group split by template_id: no template crosses splits. Stratified per
    # category so every class has test templates (otherwise one unlucky class
    # can dominate the error rate).
    test_t, val_t = set(), set()
    for cat in CATEGORIES:
        tids = sorted({r["template_id"] for r in rows if r["category"] == cat})
        rng.shuffle(tids)
        n = len(tids)
        n_test, n_val = max(1, round(n * 0.15)), max(1, round(n * 0.10))
        test_t.update(tids[:n_test])
        val_t.update(tids[n_test:n_test + n_val])
    for r in rows:
        if r["template_id"] in test_t:
            r["split"] = "test"
        elif r["template_id"] in val_t:
            r["split"] = "val"
        else:
            r["split"] = "train"

    out = out or Path(__file__).resolve().parent.parent / "data" / "reports.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "category", "urgency", "template_id", "split"])
        w.writeheader()
        w.writerows(rows)
    return rows, out


if __name__ == "__main__":
    rows, path = build()
    from collections import Counter
    print(f"wrote {len(rows)} rows -> {path}")
    print("split:", Counter(r["split"] for r in rows))
    print("category:", Counter(r["category"] for r in rows))
    print("urgency:", Counter(r["urgency"] for r in rows))
