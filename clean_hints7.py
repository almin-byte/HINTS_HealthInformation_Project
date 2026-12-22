"""
Clean the HINTS 7 public-use dataset (hints7_public.dta).

Assumes the file is read with convert_categoricals=False, so every coded
variable is still numeric (or a raw string for the few string variables).

Steps
-----
1. Yes/No variables (1 = Yes, 2 = No) and Selected/Not selected variables
   (1 = Selected, 2 = Not selected)  ->  1 / 0.
   For a hand-picked subset, the "-1 Inapplicable" code is a logical "No"
   (e.g. never uses the Internet -> did not use the Internet for health info),
   so -1 is recoded to 0 for those variables BEFORE missing codes become NaN.
   Borderline cases stay NaN until you decide (see BORDERLINE_INAPPLICABLE).
2. All remaining survey missing codes -> NaN. Only the negative codes listed
   in MISSING_CODES are touched, and the codebook shows no real negative values.
   Nine free-text "_OS" columns store the codes as text ('-1', '-9', ...);
   those are handled too.
3. Nominal geographic variables (census region/division, etc.) -> strings via
   dictionaries. Ordinal variables keep their numeric codes.
4. Reverse-code ordinal scales so higher = more (see REVERSE_CODE).
5. Drop rows with no valid answer to CancerTrustDoctor (A3a).
"""

import numpy as np
import pandas as pd

DATA_PATH = "hints7_public.dta"

# --------------------------------------------------------------------------
# Missing codes (from the HINTS 7 codebook)
#   -9 Not ascertained        -7 Web partial (question never seen)
#   -6 Filter missing         -5 Multiple responses selected in error
#   -4 Unreadable / non-conforming response
#   -2 Question answered in error (commission error)
#   -1 Inapplicable (skipped by questionnaire logic)
# --------------------------------------------------------------------------
MISSING_CODES = [-9, -7, -6, -5, -4, -2, -1]
MISSING_STR = {str(c) for c in MISSING_CODES}

# --------------------------------------------------------------------------
# Variables coded 1 = Yes, 2 = No in the codebook (40 variables)
# --------------------------------------------------------------------------
YES_NO_VARS = [
    "AdultsinHH", "CommitmentStmt", "SeekCancerInfo",
    "Internet_Cell2", "Internet_HighSpeed2",
    "Electronic2_HealthInfo", "Electronic2_MessageDoc",
    "Electronic2_TestResults", "Electronic2_MadeAppts",
    "UseDevice_Computer", "UseDevice_SmPhone", "UseDevice_Tablet",
    "UseDevice_SmWatch", "WillingShareData_HCP2", "HealthInsurance2",
    "ProbCare_WaitLong2", "ProbCare_RedoTest", "DiscriminatedMedCare2",
    "HCPEncourageOnlineRec2", "RecordsOnline2_ViewResults",
    "RecordsOnline2_ViewNotes", "UsedPortalOrganizerApp",
    "Caregiving_Professional", "TalkHealthFriends",
    "HealthLimits_Deaf", "HealthLimits_Blind", "HealthLimits_Mobility",
    "HealthLimits_Pain", "MedConditions_Diabetes", "MedConditions_HighBP",
    "MedConditions_HeartCondition", "MedConditions_LungDisease",
    "MedConditions_Depression", "Sunburned_Alcohol2", "Sunburned_Marijuana",
    "SeenFedCourtTobMessages", "Smoke100", "HeardMultiCaTest",
    "HeardChemoBrain", "EverHadCancer",
]

# Variables coded 1 = Selected, 2 = Not selected (check-all-that-apply items)
SELECTED_VARS = [
    "Telehealth_HCPRecommended", "Telehealth_WantedAdvice", "Telehealth_AvoidExposure",
    "Telehealth_Convenient", "Telehealth_AddtlHCP", "Telehealth_IncludeOthers",
    "Telehealth_Other", "OnlinePortal_PCP", "OnlinePortal_OthHCP",
    "OnlinePortal_Insurer", "OnlinePortal_Lab", "OnlinePortal_Pharmacy",
    "OnlinePortal_Hospital", "OnlinePortal_NoRec", "Caregiving_Parent",
    "Caregiving_Spouse", "Caregiving_Child2", "Caregiving_AnotherFam",
    "Caregiving_Friend", "Caregiving_No", "Caregiving_Cancer", "Caregiving_AlzNeuro",
    "Caregiving_ShortTerm", "Caregiving_LongTerm", "Caregiving_OrthoAging",
    "Caregiving_MentalHealth2", "Caregiving_Other", "Caregiving_NotSure",
    "HadTest3_Ancestry2", "HadTest3_PersonalTrait", "HadTest3_SpecificDisease",
    "HadTest3_Prenatal", "HadTest3_Other", "HadTest3_NotSure", "HadTest3_NotHad",
    "ReasonTest_DocRec", "ReasonTest_UnderstandFam", "ReasonTest_FindFam",
    "ReasonTest_PersTraits", "ReasonTest_DiseaseRisk", "ReasonTest_LearnStrategies",
    "ReasonTest_Prenatal", "ReasonTest_Gift", "ReasonTest_Other", "LabShare2_HCP",
    "LabShare2_ScientificRes", "LabShare2_ForProfitCo2", "LabShare2_LEAgencies",
    "LabShare2_HealthIns", "LabShare2_OthIns", "LabShare2_NotSure",
    "LabShare2_NotShared", "ClinTrials2_HelpingPeople", "ClinTrials2_ReceiveComp",
    "ClinTrials2_DocEncouraged", "ClinTrials2_FamEncouraged", "ClinTrials2_GetBetter",
    "ClinTrials2_NotDisruptive", "ClinTrials2_NotWilling", "Sunburned_JobOutside",
    "Sunburned_HomeOutside", "Sunburned_Sunbathing", "Sunburned_Swimming",
    "Sunburned_Exercise", "Sunburned_SportingEvent", "Sunburned_OutdoorEvent",
    "Sunburned_DayToDay", "Sunburned_Other", "Sunburned_DK", "NRTHelpQuit_ENDS",
    "NRTHelpQuit_NicPouch", "NRTHelpQuit_HeatTob", "NRTHelpQuit_ModRisk",
    "NRTHelpQuit_None", "NRTHelpQuit_DK", "TobMessages_Trusted", "TobMessages_MoreInf",
    "TobMessages_ThoughtQuit", "TobMessages_ThoughtFam", "TobMessages_LikedOrder",
    "EverUsed_ECig", "EverUsed_Cigars", "EverUsed_Hookah", "EverUsed_Smokeless",
    "EverUsed_NicPouch", "EverUsed_HeatTob", "EverUsed_ModRisk", "EverUsed_None",
    "NowUse_ECig", "NowUse_Cigars", "NowUse_Hookah", "NowUse_Smokeless",
    "NowUse_NicPouch", "NowUse_HeatTob", "NowUse_ModRisk", "NowUse_None",
    "Marijuana_NotUsed", "Marijuana_Smoking", "Marijuana_Vaping", "Marijuana_Dabbing",
    "Marijuana_Eating", "Marijuana_Drinking", "Marijuana_Lotion", "CervCaTest_Work",
    "CervCaTest_TranspCost", "CervCaTest_HCPDistance", "CervCaTest_Privacy",
    "CervCaTest_AvoidEmb", "CervCaTest_OthReasons", "CaBladder", "CaBone", "CaBreast",
    "CaBrain", "CaCervical", "CaColon", "CaEndometrial", "CaEye", "CaHeadNeck",
    "CaLeukemia", "CaLiver", "CaLung", "CaHodgkins", "CaNonHodgkin", "CaMelanoma",
    "CaMultMyeloma", "CaOral", "CaOvarian", "CaPancreatic", "CaPharyngeal",
    "CaProstate", "CaRectal", "CaRenal", "CaSkin", "CaStomach", "CaTesticular",
    "CaThyroid", "CaOther", "Occupation2_Employed", "Occupation2_OOW1Y",
    "Occupation2_OOWLess1Y", "Occupation2_Homemaker", "Occupation2_Student",
    "Occupation2_Retired", "Occupation2_Disabled", "Occupation2_Other",
    "WorkHrs_DidNotWork", "WorkHrs_EarlyAM", "WorkHrs_AM", "WorkHrs_Afternoon",
    "WorkHrs_Evening", "WorkHrs_Night", "NotHisp", "Mexican", "PuertoRican", "Cuban",
    "OthHisp", "White", "Black", "AmerInd", "AsInd", "Chinese", "Filipino", "Japanese",
    "Korean", "Vietnamese", "OthAsian", "OthPacIsl",
]

# Variables where "-1 Inapplicable" logically means "No" / "Not selected"
# because the skip rule says the behaviour/event could not have happened.
INAPPLICABLE_MEANS_NO = [
    # --- Yes/No variables ---
    # skipped because the respondent never uses the Internet (FreqUseInternet = 6)
    "Internet_Cell2", "Internet_HighSpeed2", "Electronic2_HealthInfo",
    "Electronic2_MessageDoc", "Electronic2_TestResults", "Electronic2_MadeAppts",
    # skipped because no online record access in past 12 months (AccessOnlineRecord3 = 0)
    "RecordsOnline2_ViewResults", "RecordsOnline2_ViewNotes",
    # skipped because never sunburned (TimesSunburned = 0)
    "Sunburned_Alcohol2", "Sunburned_Marijuana",
    # skipped because not a caregiver (Caregiving_No = 1)
    "Caregiving_Professional",
    # --- Selected / Not selected variables ---
] + [
    # Telehealth reasons (no telehealth visits in past 12 months)
        "Telehealth_HCPRecommended", "Telehealth_WantedAdvice",
        "Telehealth_AvoidExposure", "Telehealth_Convenient", "Telehealth_AddtlHCP",
        "Telehealth_IncludeOthers", "Telehealth_Other",
    # Caregiving details (not a caregiver)
        "Caregiving_Cancer", "Caregiving_AlzNeuro", "Caregiving_ShortTerm",
        "Caregiving_LongTerm", "Caregiving_OrthoAging", "Caregiving_MentalHealth2",
        "Caregiving_Other", "Caregiving_NotSure",
    # Sunburn circumstances (no sunburns in past 12 months)
        "Sunburned_JobOutside", "Sunburned_HomeOutside", "Sunburned_Sunbathing",
        "Sunburned_Swimming", "Sunburned_Exercise", "Sunburned_SportingEvent",
        "Sunburned_OutdoorEvent", "Sunburned_DayToDay", "Sunburned_Other",
        "Sunburned_DK",
    # Tobacco-message reactions (has not seen the messages)
        "TobMessages_Trusted", "TobMessages_MoreInf", "TobMessages_ThoughtQuit",
        "TobMessages_ThoughtFam", "TobMessages_LikedOrder",
    # Current tobacco use (never used any tobacco product)
        "NowUse_ECig", "NowUse_Cigars", "NowUse_Hookah", "NowUse_Smokeless",
        "NowUse_NicPouch", "NowUse_HeatTob", "NowUse_ModRisk", "NowUse_None",
    # Cancer types (never had cancer)
        "CaBladder", "CaBone", "CaBreast", "CaBrain", "CaCervical", "CaColon",
        "CaEndometrial", "CaEye", "CaHeadNeck", "CaLeukemia", "CaLiver", "CaLung",
        "CaHodgkins", "CaNonHodgkin", "CaMelanoma", "CaMultMyeloma", "CaOral",
        "CaOvarian", "CaPancreatic", "CaPharyngeal", "CaProstate", "CaRectal",
        "CaRenal", "CaSkin", "CaStomach", "CaTesticular", "CaThyroid", "CaOther",
]
INAPPLICABLE_MEANS_NO = list(INAPPLICABLE_MEANS_NO)

# Borderline cases: -1 stays NaN unless you decide otherwise.
# To recode a group's -1 to 0, add its key to BORDERLINE_TO_ZERO below.
BORDERLINE_INAPPLICABLE = {
    # Skipped for people with no wearable; says nothing about willingness.
    "WillingShareData_HCP2 (no wearable device)": ["WillingShareData_HCP2"],
    # -1 only means "not in the treatment group".
    "CommitmentStmt (not in treatment group)": ["CommitmentStmt"],
    # Skipped because no provider visits in past 12 months (FreqGoProvider = 0).
    "ProbCare (no provider visits in past 12 months)": [
        "ProbCare_WaitLong2", "ProbCare_RedoTest",
    ],
    "ReasonTest (never had / unsure about genetic test)": [
        "ReasonTest_DocRec", "ReasonTest_UnderstandFam", "ReasonTest_FindFam",
        "ReasonTest_PersTraits", "ReasonTest_DiseaseRisk", "ReasonTest_LearnStrategies",
        "ReasonTest_Prenatal", "ReasonTest_Gift", "ReasonTest_Other",
    ],
    "LabShare2 (never had / unsure about genetic test)": [
        "LabShare2_HCP", "LabShare2_ScientificRes", "LabShare2_ForProfitCo2",
        "LabShare2_LEAgencies", "LabShare2_HealthIns", "LabShare2_OthIns",
        "LabShare2_NotSure", "LabShare2_NotShared",
    ],
    "CervCaTest (does not need / prefers in-office screening)": [
        "CervCaTest_Work", "CervCaTest_TranspCost", "CervCaTest_HCPDistance",
        "CervCaTest_Privacy", "CervCaTest_AvoidEmb", "CervCaTest_OthReasons",
    ],
}
BORDERLINE_TO_ZERO = []   # e.g. ["ReasonTest (never had / unsure about genetic test)"]

# Multi-category variables collapsed to 1/0 (any code not listed -> error;
# a value of None means NaN)
BINARY_RECODES = {
    "smokeStat": {1: 1, 2: 0, 3: 0},               # Current = 1; Former/Never = 0
    "ECigUse": {1: 1, 2: 0, 3: 0},                 # Current = 1; Former/Never = 0
    "FamilyEverHadCancer2": {1: 1, 2: 0, 3: None}, # Yes = 1; No = 0; Not sure = NaN
    "WearableDevTrackHealth2": {1: 1, 2: 0, 3: 0}, # Yes = 1; No / Never used = 0
}

# Ordinal scales reversed so that HIGHER = MORE (more trust / agreement / use).
# value = max code of the scale; new = (max + 1) - old.
# Codebook coding is 1 = most (e.g. "A lot", "Strongly agree", "Almost
# everyday") through the highest code = least ("Not at all", "Strongly
# disagree", "Never").
REVERSE_CODE = {
    "CancerTrustDoctor": 4,          # 4 = A lot ... 1 = Not at all
    "EverythingCauseCancer": 4,      # 4 = Strongly agree ... 1 = Strongly disagree
    "PreventNotPossible": 4,
    "TooManyRecommendations": 4,
    "CancerFatal": 4,
    "FreqUseInternet": 6,            # 6 = More than once per day ... 1 = Never
    "SocMed_Visited": 5,             # 5 = Almost everyday ... 1 = Never
    "SocMed_SharedPers": 5,
    "SocMed_SharedGen": 5,
    "SocMed_Interacted": 5,
    "SocMed_WatchedVid": 5,
}
# Not reversed: IncomeRanges and PoliticalViewpoint (already
# low -> high), and the derived scales PCCScale, ISEE_Scale, phq4 and
# PROMIS_Isolation_t (already scored so higher = more of the named construct;
# their direction is defined in the HINTS History Document, not the codebook).

# --------------------------------------------------------------------------
# Code -> string dictionaries for nominal variables
# --------------------------------------------------------------------------
LABEL_MAPS = {
    "CENSDIV": {
        1: "New England", 2: "Middle Atlantic", 3: "East North Central",
        4: "West North Central", 5: "South Atlantic",
        6: "East South Central", 7: "West South Central",
        8: "Mountain", 9: "Pacific",
    },
    "CENSREG": {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"},
    "BirthSex": {1: "Female", 2: "Male", 3: "Don't know"},
    # "Less than 8 years" and "8 through 11 years" are combined
    "Education": {
        1: "< High School", 2: "< High School", 3: "High School",
        4: "Vocational or Technical", 5: "Some College",
        6: "College", 7: "Postgraduate",
    },
    "MaritalStatus": {
        1: "Married", 2: "Living as married or with a romantic partner",
        3: "Divorced", 4: "Widowed", 5: "Separated",
        6: "Single, never been married",
    },
    # AIAN, NHPI and multiple-race respondents are grouped into "Other"
    "RaceEthn": {
        1: "Hispanic", 2: "White", 3: "Black or African American",
        4: "Other", 5: "Asian", 6: "Other", 7: "Other",
    },
    "SexualOrientation_Recode": {
        1: "Lesbian or gay", 2: "Straight", 3: "Bisexual",
        4: "Something else", 5: "Don't know",
    },
    # blank string = Non-Appalachia (NOT missing)
    "APP_REGION": {" ": "Non-Appalachia", "A": "Appalachia"},
    "DRA": {1: "In the Mississippi Delta region",
            2: "Not in the Mississippi Delta region"},
    "STRATUM": {
        "HR": "High minority rural area", "HU": "High minority urban area",
        "LR": "Low minority rural area", "LU": "Low minority urban area",
    },
}

TARGET = "CancerTrustDoctor"

# Variables used in the analysis (use clean_hints7(path, relevant_only=True)
# to return only these columns).
RELEVANT_VARS = [
    "CancerTrustDoctor",
    # demographic
    "Age", "BirthSex", "WorkHrsPerWeek", "Education", "MaritalStatus",
    "RaceEthn", "TotalHousehold", "PoliticalViewpoint", "IncomeRanges",
    "SexualOrientation_Recode",
    # health
    "smokeStat", "phq4", "WeeklyMinutesModerateExercise", "ECigUse",
    "AvgDrinksPerWeek", "PCCScale", "ISEE_Scale", "PROMIS_Isolation_t",
    "EverHadCancer", "FamilyEverHadCancer2",
    "EverythingCauseCancer", "PreventNotPossible", "TooManyRecommendations",
    "CancerFatal",
    # internet & technology
    "FreqUseInternet", "WearableDevTrackHealth2",
    "SocMed_Visited", "SocMed_SharedPers", "SocMed_SharedGen",
    "SocMed_Interacted", "SocMed_WatchedVid",
]


def clean_hints7(path: str = DATA_PATH, relevant_only: bool = False) -> pd.DataFrame:
    df = pd.read_stata(path, convert_categoricals=False)

    num_cols = df.select_dtypes(include="number").columns
    str_cols = df.select_dtypes(exclude=["number", "datetime"]).columns

    # Safety check: every negative number must be a known missing code.
    neg = pd.unique(df[num_cols].to_numpy().ravel())
    neg = {x for x in neg if x < 0}
    unexpected = neg - set(MISSING_CODES)
    assert not unexpected, f"Unexpected negative values: {unexpected}"

    # 1. Yes/No and Selected/Not selected -> 1/0
    #    (and -1 -> 0 where "inapplicable" logically means "No")
    to_zero = set(INAPPLICABLE_MEANS_NO)
    for key in BORDERLINE_TO_ZERO:
        to_zero.update(BORDERLINE_INAPPLICABLE[key])
    for c in YES_NO_VARS + SELECTED_VARS:
        valid = set(df[c].dropna().unique()) - set(MISSING_CODES)
        assert valid <= {1, 2}, f"{c} has unexpected values {valid}"
        mapping = {2: 0}
        if c in to_zero:
            mapping[-1] = 0
        df[c] = df[c].replace(mapping)

    # 2. Missing codes -> NaN
    df[num_cols] = df[num_cols].mask(df[num_cols].isin(MISSING_CODES))
    for c in str_cols:
        # exact match only, so APP_REGION's ' ' is left alone
        df[c] = df[c].where(~df[c].isin(MISSING_STR), np.nan)

    # 2b. Collapse multi-category variables to 1/0
    for c, mapping in BINARY_RECODES.items():
        valid = set(df[c].dropna().unique())
        assert valid <= set(mapping), f"{c} has unexpected values {valid - set(mapping)}"
        df[c] = df[c].map(mapping).astype(float)

    # 2c. Reverse-code ordinal scales (higher = more)
    for c, top in REVERSE_CODE.items():
        valid = set(df[c].dropna().unique())
        assert valid <= set(range(1, top + 1)), f"{c} has unexpected values {valid}"
        df[c] = (top + 1) - df[c]

    # 3. Codes -> strings for nominal variables
    for c, mapping in LABEL_MAPS.items():
        mapped = df[c].map(mapping)
        bad = df[c].notna() & mapped.isna()
        assert not bad.any(), f"{c}: unmapped values {df.loc[bad, c].unique()}"
        df[c] = mapped

    # 4. Drop rows with no valid answer to CancerTrustDoctor
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    if relevant_only:
        df = df[RELEVANT_VARS]
    return df.copy()  # .copy() defragments the frame (avoids PerformanceWarning)


def group_ages(age):
    """Bin an age into '18-24', '26-39', '40-64' or '65+' (NaN -> NaN).

    The requested bins leave out age 25. Those respondents are put in
    '26-39' here; change the `age >= 25` line to `age >= 26` and add an
    `elif age >= 25: return '18-24'` branch if you prefer the other side.
    """
    if pd.isna(age):
        return np.nan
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


if __name__ == "__main__":
    out = clean_hints7()
    print("shape:", out.shape)
    print(out[TARGET].value_counts(dropna=False).sort_index())
    print("negative values left:",
          int((out.select_dtypes("number") < 0).sum().sum()))
