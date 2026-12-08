"""Image-type definitions, labeling rules and zero-shot CLIP prompts.

The research question is whether image type and focal length are related, so the
type labels must NOT be defined by anything a lens changes. Classes are defined by
SUBJECT and INTENT only - never by framing, crop tightness, background blur, or how
wide the view looks. The prompts below follow the same rule: no "close-up",
"headshot", "blurred background", "wide view", "vast", "small figure", "macro".
(Leaking those cues would make CLIP label 85mm shots "portrait" *because* they are
85mm shots, and the focal-by-type statistics would partly measure the prompts.)
"""

LABELING_RULES = """\
Label by SUBJECT and INTENT. Ignore framing, crop, background blur and how wide the view looks.

  1 portrait   One or more people are the reason the photo was taken; any scenery is incidental.
               Includes selfies, group portraits and candid photos of particular people.
  2 landscape  The place itself is the subject: nature, sea, sky, countryside, cityscapes/skylines.
               People are absent or incidental (removing them would not change what the photo is about).
  3 mix        Both the people AND the place are deliberately the subject:
               a hiker on a summit, someone posing at a landmark, a family at the beach as a travel memory.
  4 other      Everything else: animals and birds, food, plants and flowers, objects, buildings and
               architectural detail, interiors, vehicles, events / crowds / sports / concerts, documents.
  0 unsure     Genuinely ambiguous or unreadable - skip it rather than guess.
"""

PROMPTS: dict[str, list[str]] = {
    "portrait": [
        "a portrait of a person",
        "a photo of a person as the main subject",
        "a photo of a man",
        "a photo of a woman",
        "a photo of a child",
        "a photo of a couple",
        "a group portrait of a few people",
        "a fashion photo of a model",
    ],
    "landscape": [
        "a landscape photo",
        "a photo of mountains",
        "a photo of the sea and the coast",
        "a photo of a lake",
        "a photo of a forest",
        "a photo of a desert",
        "a photo of a waterfall",
        "a photo of countryside and fields",
        "a photo of a city skyline",
        "a photo of a sunset sky over the land",
    ],
    "mix": [
        "a photo of a person in a natural landscape",
        "a photo of a hiker in the mountains",
        "a photo of a person on a beach by the sea",
        "a photo of a traveler at a famous landmark",
        "a photo of people walking in the countryside",
        "a photo of a person in front of a city skyline",
        "a travel photo of a person and the place they are visiting",
    ],
    "other": [
        "a photo of food",
        "a photo of an animal",
        "a photo of a bird",
        "a photo of a wild animal",
        "a photo of a pet cat or dog",
        "a photo of an object",
        "a photo of a flower",
        "a photo of an insect",
        "a photo of a car",
        "a photo of a train or an airplane",
        "a photo of the interior of a room",
        "a photo of a building",
        "a photo of a crowd at an event",
        "a photo of a concert",
        "a sports photo",
        "a photo of a document or text",
        "a still life photo",
        "a photo of a busy street",
        "a photo of a museum exhibit",
    ],
}
