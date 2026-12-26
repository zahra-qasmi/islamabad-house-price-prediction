import re
import pandas as pd

RAW_FILE = "data/islamabad_listings.csv"
CLEAN_FILE = "data/cleaned_listings.csv"
TRAIN_FILE = "data/train.csv"
TEST_FILE = "data/test.csv"
TOP_LOCATIONS = 20
TEST_SIZE = 0.2
RANDOM_STATE = 42

MIN_PRICE = 1_000_000          # below this, the listing is a rent or an error
MAX_AREA_SQFT = 40_000         # above this, the area is wrong or it is a farmhouse
HOUSES_ONLY = False            # set to True to keep only houses (drops flats and apartments)

MARLA_SQFT = 272.25
KANAL_SQFT = 5445
SQ_M_TO_SQFT = 10.7639
SQ_YD_TO_SQFT = 9


def parse_price(text):
    """'PKR 3.5 Crore' -> 35000000, 'PKR 85 Lakh' -> 8500000."""
    if not isinstance(text, str):
        return None
    match = re.search(r"([\d.,]+)\s*(Crore|Lakh|Lac)", text, re.I)
    if not match:
        return None
    number = float(match.group(1).replace(",", ""))
    unit = match.group(2).lower()
    return number * (10_000_000 if unit == "crore" else 100_000)


def parse_area(text):
    """'5 Marla' -> square feet. Handles Marla, Kanal, Sq. Ft., Sq. Yd., Sq. M."""
    if not isinstance(text, str):
        return None
    match = re.search(r"([\d.,]+)\s*(Marla|Kanal|Sq\.?\s*Ft\.?|Sq\.?\s*Yd\.?|Sq\.?\s*M\.?)",
                      text, re.I)
    if not match:
        return None
    number = float(match.group(1).replace(",", ""))
    unit = match.group(2).lower().replace(" ", "").replace(".", "")
    if unit == "marla":
        return number * MARLA_SQFT
    if unit == "kanal":
        return number * KANAL_SQFT
    if unit == "sqft":
        return number
    if unit == "sqyd":
        return number * SQ_YD_TO_SQFT
    if unit == "sqm":
        return number * SQ_M_TO_SQFT
    return None


def location_area(location):
    """'G-11/3, G-11' -> 'G-11', 'I-16, Islamabad' -> 'I-16'."""
    if not isinstance(location, str):
        return "Unknown"
    first_part = location.split(",")[0]
    return first_part.split("/")[0].strip()


def property_id(url):
    """Listing ID from the URL, e.g. ...-55047005-1045-1.html -> '55047005'."""
    match = re.search(r"-(\d{6,})-\d+-\d+\.html", str(url))
    return match.group(1) if match else str(url)


def main():
    df = pd.read_csv(RAW_FILE)
    df = df.drop(columns=["built_year"])   # unreliable: picks up posting dates
    print("Raw rows:", len(df))

    # 1. Target and main feature
    df["price_pkr"] = df["price_raw"].apply(parse_price)
    df["area_sqft"] = df["area_raw"].apply(parse_area)
    df = df.dropna(subset=["price_pkr", "area_sqft"])
    df = df[(df["price_pkr"] > 0) & (df["area_sqft"] > 0)]
    print("After dropping rows with no price or area:", len(df))

    # 2. Remove rents, extreme prices and areas, and studio listings with wrong bedroom counts
    is_rent = (df["url"].str.contains("for_rent", case=False, na=False)
               | df["title"].str.contains("for rent", case=False, na=False))
    df = df[~is_rent]
    df = df[df["price_pkr"] >= MIN_PRICE]
    df = df[df["area_sqft"] <= MAX_AREA_SQFT]

    df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce")
    is_bad_studio = (df["title"].str.contains("studio", case=False, na=False)
                     & (df["bedrooms"] > 1))
    df = df[~is_bad_studio]

    if HOUSES_ONLY:
        df = df[df["property_type"].str.contains("house", case=False, na=False)]
    print("After removing rents, extreme values and bad studio rows:", len(df))

    # 3. Remove duplicates (same Zameen ID, then same title/price/area/location)
    df["property_id"] = df["url"].apply(property_id)
    df = df.drop_duplicates(subset=["property_id"])
    df = df.drop_duplicates(subset=["title", "price_pkr", "area_sqft", "location"])
    print("After removing duplicates:", len(df))

    # 4. Location: keep the 20 most common areas, group the rest as "Other"
    df["location_area"] = df["location"].apply(location_area)
    top = df["location_area"].value_counts().head(TOP_LOCATIONS).index
    df["location_area"] = df["location_area"].where(df["location_area"].isin(top), "Other")

    # 5. Missing values
    for col in ["bedrooms", "bathrooms"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())
    for col in ["parking", "servant_quarters", "store_rooms", "kitchens"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # 6. Convert categories to numbers (one-hot encoding)
    df = pd.get_dummies(df, columns=["property_type", "location_area"], dtype=int)

    # 7. Save the cleaned file (keeps url for tracing)
    df.drop(columns=["title", "price_raw", "area_raw", "location",
                     "drawing_rooms", "property_id"]).to_csv(CLEAN_FILE, index=False)

    # 8. Train-test split (without url and helper columns)
    model_df = df.drop(columns=["url", "title", "price_raw", "area_raw", "location",
                                "drawing_rooms", "property_id"])
    test = model_df.sample(frac=TEST_SIZE, random_state=RANDOM_STATE)
    train = model_df.drop(test.index)
    train.to_csv(TRAIN_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)

    print("\nTrain rows:", len(train))
    print("Test rows:", len(test))
    print("\nPrice (PKR) summary:")
    print(model_df["price_pkr"].describe().round(0))
    print("\nArea (sq ft) summary:")
    print(model_df["area_sqft"].describe().round(0))
    print("\nSaved:", CLEAN_FILE, TRAIN_FILE, TEST_FILE)


if __name__ == "__main__":
    main()