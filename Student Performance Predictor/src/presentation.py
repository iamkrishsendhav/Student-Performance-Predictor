"""User-facing labels and raw-value choices for the prediction form."""

from typing import TypeAlias

OptionValue: TypeAlias = str | int

FIELD_LABELS: dict[str, str] = {
    "school": "School",
    "sex": "Student's sex",
    "age": "Student age",
    "address": "Residential area",
    "famsize": "Family size group",
    "Pstatus": "Parents living together",
    "Medu": "Mother's education",
    "Fedu": "Father's education",
    "Mjob": "Mother's occupation",
    "Fjob": "Father's occupation",
    "reason": "Reason for school selection",
    "guardian": "Primary guardian",
    "traveltime": "Travel time to school",
    "studytime": "Weekly study hours",
    "failures": "Previous class failures",
    "schoolsup": "School support",
    "famsup": "Family support",
    "paid": "Private tuition",
    "activities": "Extracurricular activities",
    "nursery": "Nursery school attendance",
    "higher": "Plans for higher studies",
    "internet": "Internet access at home",
    "romantic": "Romantic relationship status",
    "famrel": "Family relationship quality",
    "freetime": "Free-time activity level",
    "goout": "Social outings frequency",
    "Dalc": "Weekday alcohol-use rating",
    "Walc": "Weekend alcohol-use rating",
    "health": "Self-reported health rating",
}

FIELD_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Student Profile", ("school", "sex", "age", "address")),
    (
        "Family Background",
        (
            "famsize",
            "Pstatus",
            "Mjob",
            "Fjob",
            "Medu",
            "Fedu",
            "guardian",
            "reason",
        ),
    ),
    (
        "Academic Background",
        ("failures", "higher", "romantic"),
    ),
    (
        "Study Habits and Support",
        (
            "traveltime",
            "studytime",
            "schoolsup",
            "famsup",
            "paid",
            "activities",
            "nursery",
        ),
    ),
    (
        "Lifestyle and Wellbeing",
        (
            "internet",
            "goout",
            "health",
            "Dalc",
            "Walc",
            "famrel",
            "freetime",
        ),
    ),
)

# Keys are the original values expected by the fitted preprocessing pipeline.
# Streamlit's format_func changes only what the user sees, not the submitted value.
DISPLAY_OPTIONS: dict[str, dict[OptionValue, str]] = {
    "school": {
        "GP": "School A (Original code: GP)",
        "MS": "School B (Original code: MS)",
    },
    "sex": {"F": "Female (F)", "M": "Male (M)"},
    "address": {"U": "Urban (U)", "R": "Rural (R)"},
    "famsize": {
        "LE3": "3 or fewer family members (LE3)",
        "GT3": "More than 3 family members (GT3)",
    },
    "Pstatus": {
        "T": "Yes - parents live together (T)",
        "A": "No - parents live apart (A)",
    },
    "Medu": {
        0: "0 - No formal education",
        1: "1 - Primary education (4th grade)",
        2: "2 - 5th to 9th grade",
        3: "3 - Secondary education",
        4: "4 - Higher education",
    },
    "Fedu": {
        0: "0 - No formal education",
        1: "1 - Primary education (4th grade)",
        2: "2 - 5th to 9th grade",
        3: "3 - Secondary education",
        4: "4 - Higher education",
    },
    "Mjob": {
        "teacher": "Teacher",
        "health": "Healthcare-related occupation",
        "services": "Public services (e.g., administration or police)",
        "at_home": "At home",
        "other": "Other occupation",
    },
    "Fjob": {
        "teacher": "Teacher",
        "health": "Healthcare-related occupation",
        "services": "Public services (e.g., administration or police)",
        "at_home": "At home",
        "other": "Other occupation",
    },
    "reason": {
        "home": "Close to home",
        "reputation": "School reputation",
        "course": "Course preference",
        "other": "Other reason",
    },
    "guardian": {
        "mother": "Mother",
        "father": "Father",
        "other": "Other guardian",
    },
    "traveltime": {
        1: "1 - Less than 15 minutes",
        2: "2 - 15 to 30 minutes",
        3: "3 - 30 to 60 minutes",
        4: "4 - More than 60 minutes",
    },
    "studytime": {
        1: "1 - Less than 2 hours",
        2: "2 - 2 to 5 hours",
        3: "3 - 5 to 10 hours",
        4: "4 - More than 10 hours",
    },
    # The source documentation's failure-count coding conflicts with observed values.
    "failures": {
        0: "0 - Observed code (description unclear)",
        1: "1 - One previous failure",
        2: "2 - Two previous failures",
        3: "3 - Observed code (description unclear)",
    },
    "schoolsup": {"yes": "Yes", "no": "No"},
    "famsup": {"yes": "Yes", "no": "No"},
    "paid": {"yes": "Yes", "no": "No"},
    "activities": {"yes": "Yes", "no": "No"},
    "nursery": {"yes": "Yes", "no": "No"},
    "higher": {"yes": "Yes", "no": "No"},
    "internet": {"yes": "Yes", "no": "No"},
    "romantic": {"yes": "Yes", "no": "No"},
    "famrel": {
        1: "1 - Very bad",
        2: "2 - Rating level 2",
        3: "3 - Rating level 3",
        4: "4 - Rating level 4",
        5: "5 - Excellent",
    },
    "freetime": {
        1: "1 - Very low",
        2: "2 - Rating level 2",
        3: "3 - Rating level 3",
        4: "4 - Rating level 4",
        5: "5 - Very high",
    },
    "goout": {
        1: "1 - Very low",
        2: "2 - Rating level 2",
        3: "3 - Rating level 3",
        4: "4 - Rating level 4",
        5: "5 - Very high",
    },
    "Dalc": {
        1: "1 - Very low",
        2: "2 - Rating level 2",
        3: "3 - Rating level 3",
        4: "4 - Rating level 4",
        5: "5 - Very high",
    },
    "Walc": {
        1: "1 - Very low",
        2: "2 - Rating level 2",
        3: "3 - Rating level 3",
        4: "4 - Rating level 4",
        5: "5 - Very high",
    },
    "health": {
        1: "1 - Very bad",
        2: "2 - Rating level 2",
        3: "3 - Rating level 3",
        4: "4 - Rating level 4",
        5: "5 - Very good",
    },
}

FIELD_HELP: dict[str, str] = {
    "school": "The dataset uses anonymized codes for two Portuguese schools.",
    "sex": "Select the value matching the student's dataset category.",
    "age": "Student age in years (15 to 22 in this dataset).",
    "address": "Whether the student's home area is urban or rural.",
    "famsize": "Select the household-size group recorded in the source dataset.",
    "Pstatus": "Whether the student's parents live together.",
    "Medu": "Mother's education level, using the source dataset scale.",
    "Fedu": "Father's education level, using the source dataset scale.",
    "Mjob": "Mother's occupation category recorded in the source dataset.",
    "Fjob": "Father's occupation category recorded in the source dataset.",
    "reason": "The recorded reason for selecting the school.",
    "guardian": "The student's primary guardian.",
    "traveltime": "Usual one-way travel time from home to school.",
    "studytime": "Usual weekly study-time range outside school.",
    "failures": (
        "The bundled documentation and observed codes differ; values are kept "
        "exactly as recorded."
    ),
    "schoolsup": "Whether the student receives extra educational support at school.",
    "famsup": "Whether the student receives educational support from family.",
    "paid": "Whether the student takes extra paid classes in the course subject.",
    "activities": "Whether the student participates in extracurricular activities.",
    "nursery": "Whether the student attended nursery school.",
    "higher": "Whether the student plans to pursue higher education.",
    "internet": "Whether the student's home has internet access.",
    "romantic": "Whether the student reports being in a romantic relationship.",
    "famrel": "Family relationship quality (1 = very bad; 5 = excellent).",
    "freetime": "Free time after school (1 = very low; 5 = very high).",
    "goout": "Going out with friends (1 = very low; 5 = very high).",
    "Dalc": "Workday alcohol-use rating (1 = very low; 5 = very high).",
    "Walc": "Weekend alcohol-use rating (1 = very low; 5 = very high).",
    "health": "Self-reported health (1 = very bad; 5 = very good).",
}

DEFAULT_VALUES: dict[str, OptionValue] = {
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 2,
    "Fedu": 2,
    "Mjob": "other",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "yes",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 1,
    "health": 5,
}


def display_option(feature: str, original_value: OptionValue) -> str:
    """Return a display label while leaving the underlying value unchanged."""
    return DISPLAY_OPTIONS[feature][original_value]

