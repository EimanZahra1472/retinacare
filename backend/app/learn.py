"""Eye Health Learning Center: six short articles.

Each article was written from ONE public patient-information page (listed in `sources`), read on
2026-12-19, and says nothing that page does not say. Treatment details are left out on purpose
(the app gives no treatment advice). "Dataset labels" names the related label codes of the
MedIMeta fundus / RFMiD task, so the reader can connect the article to the model's outputs; it is
not a claim that the label and the disease are the same thing.
Content drafted by Claude Code (see docs/AI_USAGE.md); to be checked by the students.
"key_points" only restate sentences of the same article.
"""
from __future__ import annotations

ACCESSED = "2026-12-19"
NOTE = ("General information only, not medical advice. Anyone worried about their eyes or vision "
        "should see an eye care professional.")


def _src(title: str, url: str, publisher: str) -> list[dict]:
    return [{"title": title, "url": url, "publisher": publisher, "accessed": ACCESSED}]


NEI = "National Eye Institute (NIH)"
NEI_BASE = "https://www.nei.nih.gov/learn-about-eye-health/eye-conditions-and-diseases/"

ARTICLES: list[dict] = [
    {
        "id": "diabetic-retinopathy",
        "key_points": ["Affects blood vessels in the retina of people with diabetes.", "The early stages usually have no symptoms.", "NEI advises a dilated eye exam at least once a year for people with diabetes."],
        "title": "Diabetic retinopathy",
        "dataset_labels": ["DR"],
        "summary": "An eye condition that can cause vision loss and blindness in people who have diabetes. "
                   "It affects blood vessels in the retina.",
        "sections": [
            {"heading": "Who is at risk",
             "text": "Anyone with any kind of diabetes (type 1, type 2 or gestational). The risk grows the longer "
                     "a person has diabetes; over time, more than half of people with diabetes develop it. High "
                     "blood pressure or high cholesterol together with diabetes increase the risk, and pregnant "
                     "women with diabetes are at high risk."},
            {"heading": "Symptoms",
             "text": "The early stages usually have no symptoms. Some people notice trouble reading or seeing "
                     "far-away objects. Later, bleeding inside the eye can cause dark floating spots or streaks "
                     "that look like cobwebs."},
            {"heading": "How it is found",
             "text": "Eye doctors check for it as part of a dilated eye exam. NEI advises people with diabetes to "
                     "have a dilated eye exam at least once a year, because finding it early helps protect vision."},
            {"heading": "In this dataset", "text": "Label DR. " + NOTE},
        ],
        "sources": _src("Diabetic Retinopathy (last updated 11 Sep 2025)", NEI_BASE + "diabetic-retinopathy", NEI),
    },
    {
        "id": "amd",
        "key_points": ["Ageing damages the macula and can blur central vision.", "Early AMD has no symptoms; wavy straight lines are a warning sign of late AMD.", "Found in a comprehensive dilated eye exam, sometimes with OCT imaging."],
        "title": "Age-related macular degeneration (AMD)",
        "dataset_labels": ["ARMD"],
        "summary": "An eye disease that can blur central vision. It happens when ageing damages the macula, "
                   "a part of the retina.",
        "sections": [
            {"heading": "Who is at risk",
             "text": "The risk increases with age; people aged 55 and older are more likely to have AMD. Risk is "
                     "also higher with a family history of AMD, in Caucasian people, and in people who smoke."},
            {"heading": "Symptoms",
             "text": "Early AMD has no symptoms. In late AMD, straight lines can start to look wavy or crooked, "
                     "and there may be a blurry area near the centre of vision. Wavy straight lines are a "
                     "warning sign of late AMD."},
            {"heading": "How it is found",
             "text": "Eye doctors check for AMD as part of a comprehensive dilated eye exam, sometimes with an "
                     "imaging test called optical coherence tomography (OCT). Because early AMD has no symptoms, "
                     "NEI stresses regular eye exams rather than waiting for vision to change."},
            {"heading": "In this dataset", "text": "Label ARMD. " + NOTE},
        ],
        "sources": _src("Age-Related Macular Degeneration (AMD) (last updated 22 Jun 2021)",
                        NEI_BASE + "age-related-macular-degeneration", NEI),
    },
    {
        "id": "glaucoma",
        "key_points": ["Damages the optic nerve and can cause vision loss.", "Usually no symptoms at first; half of people with glaucoma do not know they have it.", "Found only by a comprehensive dilated eye exam."],
        "title": "Glaucoma",
        "dataset_labels": ["ODC"],
        "summary": "A group of eye diseases that can cause vision loss and blindness by damaging the optic "
                   "nerve at the back of the eye.",
        "sections": [
            {"heading": "Who is at risk",
             "text": "People over 60 (especially Hispanic/Latino people), African American people over 40, and "
                     "people with a family history of glaucoma. NEI notes there is no way to prevent glaucoma."},
            {"heading": "Symptoms",
             "text": "At first there are usually no symptoms; vision loss usually starts at the sides (peripheral "
                     "vision). Half of people with glaucoma do not know they have it. A less common type, "
                     "angle-closure glaucoma, can cause sudden intense eye pain, nausea, a red eye and blurry "
                     "vision, and needs care immediately."},
            {"heading": "How it is found",
             "text": "The only way to find out is a comprehensive dilated eye exam, which includes a visual field "
                     "test of side vision. NEI advises people at higher risk to have one every 1 to 2 years, so "
                     "glaucoma can be found before it affects vision."},
            {"heading": "In this dataset",
             "text": "Related label: ODC (optic disc cupping), a finding at the optic nerve head. The source page "
                     "does not discuss this label. " + NOTE},
        ],
        "sources": _src("Glaucoma (last updated 19 Aug 2026)", NEI_BASE + "glaucoma", NEI),
    },
    {
        "id": "myopia",
        "key_points": ["Far-away objects look blurry because light focuses in front of the retina.", "Usually starts between ages 6 and 14.", "Found in a comprehensive eye exam."],
        "title": "Nearsightedness (myopia)",
        "dataset_labels": ["MYA"],
        "summary": "A refractive error that makes far-away objects look blurry, because light focuses in front "
                   "of the retina instead of on it.",
        "sections": [
            {"heading": "Who is at risk",
             "text": "Anyone can be nearsighted; the risk is higher if family members are. It usually starts "
                     "between ages 6 and 14 and gets worse until the early twenties. Children who spend more time "
                     "outdoors are less likely to be nearsighted, though experts are not sure why."},
            {"heading": "Cause and symptoms",
             "text": "It happens when the eyeball grows too long from front to back, or when the cornea or lens "
                     "has a different shape. Signs include trouble seeing distant things, squinting and eye "
                     "strain; mild cases may have no symptoms. High myopia may carry a higher risk of retinal "
                     "detachment."},
            {"heading": "How it is found",
             "text": "Eye doctors check for it as part of a comprehensive eye exam; NEI recommends regular eye exams."},
            {"heading": "In this dataset", "text": "Label MYA. " + NOTE},
        ],
        "sources": _src("Nearsightedness (Myopia) (last updated 4 Dec 2024)", NEI_BASE + "nearsightedness-myopia", NEI),
    },
    {
        "id": "macular-hole",
        "key_points": ["An opening in the macula that can blur central vision.", "Straight lines can look bent or wavy early on.", "Found with OCT imaging and a dilated eye exam."],
        "title": "Macular hole",
        "dataset_labels": ["MHL"],
        "summary": "A rare eye condition in which an opening forms in the macula, usually after it has been "
                   "stretched or pulled. It can blur central vision.",
        "sections": [
            {"heading": "Who is at risk",
             "text": "People aged 60 or older, people who are very nearsighted, and people who have had an eye "
                     "injury or eye surgery. About 1 in 10 people with a macular hole in one eye develop one in "
                     "the other eye."},
            {"heading": "Symptoms",
             "text": "If the other eye sees well, there may be no noticeable symptoms. Early on, things in the "
                     "centre of vision can look distorted or blurry and straight lines can look bent or wavy; "
                     "later there can be a blurred or blind spot in central vision."},
            {"heading": "How it is found",
             "text": "With an imaging test called optical coherence tomography (OCT), together with a dilated "
                     "eye exam. NEI notes that outcomes are best when a macular hole is caught early."},
            {"heading": "In this dataset", "text": "Label MHL. " + NOTE},
        ],
        "sources": _src("Macular Hole (last updated 4 Dec 2024)", NEI_BASE + "macular-hole", NEI),
    },
    {
        "id": "retinal-artery-occlusion",
        "key_points": ["A blockage in a small artery that carries blood to the retina.", "Causes sudden blurring or loss of vision in all or part of one eye.", "Very rare in this dataset."],
        "title": "Retinal artery occlusion",
        "dataset_labels": ["CRAO", "BRAO"],
        "summary": "A blockage in one of the small arteries that carry blood to the retina.",
        "sections": [
            {"heading": "Risk factors",
             "text": "The source lists carotid artery disease, diabetes, atrial fibrillation, heart valve problems, "
                     "high cholesterol, high blood pressure, intravenous drug use and temporal arteritis."},
            {"heading": "Symptoms",
             "text": "Sudden blurring or loss of vision in all or part of one eye."},
            {"heading": "How it is found",
             "text": "Examination of the retina after dilating the pupil, fluorescein angiography and retinal "
                     "photography are among the tests listed. The source notes that people with a blocked "
                     "retinal artery may not get their vision back."},
            {"heading": "In this dataset",
             "text": "Labels CRAO (central retinal artery occlusion) and BRAO (branch retinal artery occlusion), "
                     "both very rare in the dataset. " + NOTE},
        ],
        "sources": _src("Retinal artery occlusion, MedlinePlus Medical Encyclopedia (review date 27 Jan 2026)",
                        "https://medlineplus.gov/ency/article/001028.htm",
                        "MedlinePlus, U.S. National Library of Medicine (content by A.D.A.M.)"),
    },
]
