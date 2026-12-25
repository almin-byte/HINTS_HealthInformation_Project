"""
Map HINTS 7 response codes to their codebook strings for the categorical
variables in the analysis.

Assumes `df` already has:
  * only your selected columns,
  * rows with -7, -6, -5, -4, -2 removed,
  * -1 replaced with the string "Not Applicable",
  * -9 replaced with the string "No Response".
Those two strings (and NaN) are left untouched; only numeric codes are mapped.

Usage:
    from decode_categories import decode_categories
    df = decode_categories(df)
"""

import pandas as pd
import numpy as np

SPECIAL = {"Not Applicable", "No Response"}

AGREE_4 = {1: "Strongly agree", 2: "Somewhat agree",
           3: "Somewhat disagree", 4: "Strongly disagree"}
SOCMED_5 = {1: "Almost everyday", 2: "At least once a week",
            3: "A few times a month", 4: "Less than once a month", 5: "Never"}
CURRENT_FORMER_NEVER = {1: "Current", 2: "Former", 3: "Never"}

CATEGORY_MAPS = {
    "CancerTrustDoctor": {1: "A lot", 2: "Some", 3: "A little", 4: "Not at all"},
    "BirthSex": {1: "Female", 2: "Male", 3: "Don't know"},
    "Education": {
        1: "Less than 8 years", 2: "8 through 11 years",
        3: "12 years or completed high school",
        4: "Post high school training other than college (vocational or technical)",
        5: "Some college", 6: "College graduate", 7: "Postgraduate",
    },
    "MaritalStatus": {
        1: "Married",
        2: "Living as married or living with a romantic partner",
        3: "Divorced", 4: "Widowed", 5: "Separated",
        6: "Single, never been married",
    },
    "RaceEthn": {
        1: "Hispanic", 2: "White",
        3: "Black or African American",
        4: "American Indian or Alaska Native",
        5: "Asian",
        6: "Native Hawaiian or other Pacific Islander",
        7: "Multiple Races Mentioned",
    },
    "PoliticalViewpoint": {
        1: "Very Liberal", 2: "Liberal", 3: "Somewhat Liberal", 4: "Moderate",
        5: "Somewhat Conservative", 6: "Conservative", 7: "Very Conservative",
    },
    "IncomeRanges": {
        1: "$0 to $9,999", 2: "$10,000 to $14,999", 3: "$15,000 to $19,999",
        4: "$20,000 to $34,999", 5: "$35,000 to $49,999",
        6: "$50,000 to $74,999", 7: "$75,000 to $99,999",
        8: "$100,000 to $199,999", 9: "$200,000 or more",
    },
    "SexualOrientation_Recode": {
        1: "Lesbian or gay", 2: "Straight",
        3: "Bisexual", 4: "Something else", 5: "Don't know",
    },
    "smokeStat": CURRENT_FORMER_NEVER,
    "ECigUse": CURRENT_FORMER_NEVER,
    "EverHadCancer": {1: "Yes", 2: "No"},
    "FamilyEverHadCancer2": {1: "Yes", 2: "No", 3: "Not sure"},
    "EverythingCauseCancer": AGREE_4,
    "PreventNotPossible": AGREE_4,
    "TooManyRecommendations": AGREE_4,
    "CancerFatal": AGREE_4,
    "FreqUseInternet": {
        1: "More than once per day", 2: "About once per day",
        3: "A few times a week", 4: "Less than once per week",
        5: "Rarely", 6: "Never",
    },
    "WearableDevTrackHealth2": {
        1: "Yes", 2: "Not in the past 12 months",
        3: "Never",
    },
    "SocMed_Visited": SOCMED_5,
    "SocMed_SharedPers": SOCMED_5,
    "SocMed_SharedGen": SOCMED_5,
    "SocMed_Interacted": SOCMED_5,
    "SocMed_WatchedVid": SOCMED_5,
}
# Left numeric (not categorical): Age, WorkHrsPerWeek, TotalHousehold, phq4,
# WeeklyMinutesModerateExercise, AvgDrinksPerWeek, PCCScale, ISEE_Scale,
# PROMIS_Isolation_t.


def decode_categories(df: pd.DataFrame, maps: dict = CATEGORY_MAPS) -> pd.DataFrame:
    """Return a copy of df with numeric codes replaced by strings.

    Values that are NaN, 'Not Applicable' or 'No Response' pass through
    unchanged. Any other value that has no mapping raises an error instead of
    silently turning into NaN.
    """
    df = df.copy()
    for col, mapping in maps.items():
        if col not in df.columns:
            continue
        leftover = {v for v in df[col].dropna().unique()
                    if v not in mapping and v not in SPECIAL}
        if leftover:
            raise ValueError(f"{col}: no label for values {sorted(map(str, leftover))}")
        df[col] = df[col].map(lambda x: mapping.get(x, x))
    return df

def group_ages(age):
    """Bin an age into '18-24', '26-39', '40-64' or '65+' (NaN -> NaN).

    The requested bins leave out age 25. Those respondents are put in
    '26-39' here; change the `age >= 25` line to `age >= 26` and add an
    `elif age >= 25: return '18-24'` branch if you prefer the other side.
    """
    if pd.isna(age):
        return np.nan
    if type(age) == str:
        return age
    if age >= 65:
        return "65+"
    elif age >= 40:
        return "40-64"
    elif age >= 26:          # includes age 25 (see docstring)
        return "26-39"
    elif age >= 18:
        return "18-25"
    return np.nan            # under 18 (not in HINTS)


WORKHRS_ORDER = ["Not Working", "0", "1-19", "20-34", "35-40", "41-49", "50+"]


def group_workhrs(hrs, employed=None):
    """Bin WorkHrsPerWeek into 'Not Working', '0', '1-19', '20-34', '35-40',
    '41-49' or '50+' (NaN -> NaN).

    Respondents reporting 0 hours are split using `employed` (the cleaned
    Occupation2_Employed value, 1 = selected 'Employed', 0 = did not):
      employed == 0   -> 'Not Working'
      employed == 1   -> '0'  (employed but working 0 hours)
      employed is NaN -> NaN  (cannot tell)
    If `employed` is not supplied, every 0-hour respondent is labelled '0'.
    Only the 0-hour group is split; people with hours > 0 are binned by hours
    whatever their employment answer.

    Non-integer hours are handled by the cutoffs (19.5 -> '1-19',
    40.5 -> '41-49').

    Usage:
        df["WorkHrsGroup"] = df.apply(
            lambda r: group_workhrs(r["WorkHrsPerWeek"], r["Occupation2_Employed"]),
            axis=1)
    """
    if pd.isna(hrs):
        return np.nan
    if type(hrs) == str:
        return hrs
    if hrs <= 0:
        if employed is None:
            return "0"
        if pd.isna(employed):
            return np.nan
        return "0" if employed == 1 else "Not Working"
    elif hrs < 20:
        return "1-19"
    elif hrs < 35:
        return "20-34"
    elif hrs <= 40:
        return "35-40"
    elif hrs < 50:
        return "41-49"
    return "50+"