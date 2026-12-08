"""
Shared label schema for Civic311.

Every category maps to the Cupertino department that would actually own the
report, plus a realistic first-response SLA. These mappings are the part a
city reviewer checks first, so they are kept explicit and auditable.
"""

CATEGORIES = [
    "pothole_street",
    "sidewalk_hazard",
    "streetlight",
    "tree_vegetation",
    "graffiti",
    "illegal_dumping",
    "water_drain",
    "traffic_sign",
    "park_facility",
    "abandoned_vehicle",
]

CATEGORY_LABELS = {
    "pothole_street": "Street damage / pothole",
    "sidewalk_hazard": "Sidewalk or curb hazard",
    "streetlight": "Streetlight outage",
    "tree_vegetation": "Tree or vegetation hazard",
    "graffiti": "Graffiti / vandalism",
    "illegal_dumping": "Illegal dumping / overflowing bin",
    "water_drain": "Water leak / storm drain",
    "traffic_sign": "Traffic sign, crosswalk or speeding",
    "park_facility": "Park or playground maintenance",
    "abandoned_vehicle": "Abandoned vehicle",
}

DEPARTMENTS = {
    "pothole_street": "Public Works - Streets",
    "sidewalk_hazard": "Public Works - Streets",
    "streetlight": "Public Works - Electrical",
    "tree_vegetation": "Public Works - Urban Forestry",
    "graffiti": "Code Enforcement",
    "illegal_dumping": "Environmental Services",
    "water_drain": "Environmental Services - Water & Sewer",
    "traffic_sign": "Public Works - Traffic Engineering",
    "park_facility": "Parks & Recreation",
    "abandoned_vehicle": "Code Enforcement / Sheriff Patrol",
}

# Working-day target for first response, mirroring typical 311 service levels.
SLA_DAYS = {
    "pothole_street": 5,
    "sidewalk_hazard": 10,
    "streetlight": 3,
    "tree_vegetation": 2,
    "graffiti": 3,
    "illegal_dumping": 2,
    "water_drain": 1,
    "traffic_sign": 5,
    "park_facility": 3,
    "abandoned_vehicle": 7,
}
