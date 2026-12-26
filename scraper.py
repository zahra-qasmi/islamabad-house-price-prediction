import os
import re
import time
import random
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

# ---------------- SETTINGS ----------------
BASE_URL = "https://www.zameen.com/Homes/Islamabad-3-"
PAGES = 50
MAX_LISTINGS = 1000
OUTPUT_FILE = "data/islamabad_listings.csv"
HEADLESS = False

COLUMNS = [
    "url", "title", "price_raw", "area_raw", "location", "property_type",
    "bedrooms", "bathrooms", "built_year", "parking",
    "servant_quarters", "store_rooms", "kitchens", "drawing_rooms",
]

LABELS = {
    "Bedrooms": "bedrooms",
    "Bathrooms": "bathrooms",
    "Built in year": "built_year",
    "Parking Spaces": "parking",
    "Servant Quarters": "servant_quarters",
    "Store Rooms": "store_rooms",
    "Kitchens": "kitchens",
    "Drawing Room": "drawing_rooms",
    "Drawing Rooms": "drawing_rooms",
}

NUMBER_COLUMNS = ["bedrooms", "bathrooms", "built_year", "parking",
                  "servant_quarters", "store_rooms", "kitchens", "drawing_rooms"]

AREA_RE = re.compile(r"^[\d.,]+\s*(Marla|Kanal|Sq\.?\s*Ft\.?|Sq\.?\s*Yd\.?|Sq\.?\s*M\.?)$", re.I)
TYPE_RE = re.compile(r"^(Penthouse|Farm House|Upper Portion|Lower Portion|Apartment|Flat|House|Room)\s*\d*$", re.I)
PRICE_PATTERN = re.compile(r"PKR\s*[\d.,]+\s*(?:Crore|Lakh|Lac)\b(?!\s*/\s*month)", re.I)
BAD_LOCATION_WORDS = ["sale", "pkr", "marla", "kanal", "bedroom", "bath", "guides",
                      "tips", "news", "blog", "agency", "property", "zameen", "added",
                      "updated", "call", "whatsapp", "trusted"]


# ---------------- BROWSER ----------------
def start_browser():
    options = Options()
    if HEADLESS:
        options.add_argument("--headless=new")
    options.add_argument("--window-size=1280,900")
    options.add_argument("--lang=en-US")
    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(45)
    return driver


def restart_browser(driver):
    """Close a frozen browser and open a fresh one."""
    print("  Restarting browser...")
    try:
        driver.quit()
    except Exception:
        pass
    time.sleep(10)
    return start_browser()


def get_soup(driver, url, retries=2):
    """Open a page in Chrome and return BeautifulSoup. Returns None if blocked."""
    for attempt in range(retries):
        try:
            driver.get(url)
            time.sleep(random.uniform(3, 5))
            html = driver.page_source
            title = driver.title.lower()
        except Exception as error:
            # Browser problem (timeout, crash). Let main() restart it.
            raise RuntimeError(f"Browser problem: {type(error).__name__}") from error

        if "access denied" in title or "captcha" in title or len(html) < 5000:
            print("  Page looks blocked or empty. Waiting before retry.")
            time.sleep(60 * (attempt + 1))
            continue
        return BeautifulSoup(html, "lxml")
    return None


def polite_sleep():
    time.sleep(random.uniform(3, 6))


# ---------------- TEXT HELPERS ----------------
def text_lines(element):
    text = element.get_text("\n", strip=True)
    return [line.strip() for line in text.split("\n") if line.strip()]


def value_after_label(lines, label):
    for i, line in enumerate(lines[:-1]):
        if line.lower() == label.lower():
            next_line = lines[i + 1]
            if re.search(r"\d", next_line):
                return next_line
    return None


def extract_number(text):
    if not text:
        return None
    match = re.search(r"\d+(\.\d+)?", text)
    return match.group(0) if match else None


def find_price(card_lines):
    joined = " ".join(card_lines).replace("\xa0", " ")
    matches = [m.group(0) for m in PRICE_PATTERN.finditer(joined)]
    for m in matches:
        if "crore" in m.lower():
            return m
    return matches[0] if matches else None


def find_location(card_lines):
    for line in card_lines:
        if "," not in line or len(line) > 90:
            continue
        if line.endswith(".") or line.startswith("PKR"):
            continue
        if any(word in line.lower() for word in BAD_LOCATION_WORDS):
            continue
        return line
    return None


def find_area(card_lines):
    return next((l for l in card_lines if AREA_RE.match(l)), None)


def find_type(card_lines):
    for line in card_lines:
        match = TYPE_RE.match(line)
        if match:
            return match.group(1)
    return None


# ---------------- SEARCH PAGE ----------------
def unique_links(element):
    return {a.get("href") for a in element.select("a[href*='/Property/']")}


def card_container(anchor):
    container = anchor
    for _ in range(10):
        parent = container.parent
        if parent is None or len(unique_links(parent)) > 1:
            break
        container = parent
        if PRICE_PATTERN.search(container.get_text(" ").replace("\xa0", " ")):
            break
    return container


def get_listing_cards(driver, page_number):
    soup = get_soup(driver, f"{BASE_URL}{page_number}.html")
    if soup is None:
        return {}
    cards = {}
    for anchor in soup.select("a[href*='/Property/']"):
        href = anchor.get("href")
        if not href:
            continue
        if not href.startswith("http"):
            href = "https://www.zameen.com" + href
        if href in cards:
            continue
        cards[href] = text_lines(card_container(anchor))
    return cards


# ---------------- LISTING PAGE ----------------
def parse_detail_rooms(driver, url):
    soup = get_soup(driver, url)
    if soup is None:
        return None
    lines = text_lines(soup)
    result = {}
    for label, column in LABELS.items():
        if result.get(column) is None:
            result[column] = value_after_label(lines, label)
    h1 = soup.find("h1")
    result["title"] = h1.get_text(strip=True) if h1 else None
    return result


def build_row(url, card_lines, detail):
    row = {column: None for column in COLUMNS}
    row["url"] = url
    row["price_raw"] = find_price(card_lines)
    row["location"] = find_location(card_lines)
    row["area_raw"] = find_area(card_lines)
    row["property_type"] = find_type(card_lines)
    row["title"] = detail.get("title")
    for column in NUMBER_COLUMNS:
        row[column] = extract_number(detail.get(column))
    return row


# ---------------- SAVING ----------------
def load_existing():
    if os.path.exists(OUTPUT_FILE):
        df = pd.read_csv(OUTPUT_FILE)
        df = df.where(pd.notnull(df), None)
        return df.to_dict("records")
    return []


def save_csv(rows):
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates(subset="url")
    df.to_csv(OUTPUT_FILE, index=False)
    return len(df)


# ---------------- MAIN ----------------
def main():
    rows = load_existing()
    seen = {row["url"] for row in rows}
    print(f"Starting with {len(rows)} rows already saved.")

    driver = start_browser()
    try:
        for page in range(1, PAGES + 1):
            if len(rows) >= MAX_LISTINGS:
                break

            print(f"\nSearch page {page}")
            try:
                cards = get_listing_cards(driver, page)
            except RuntimeError:
                driver = restart_browser(driver)
                cards = get_listing_cards(driver, page)

            if not cards:
                print("No listings found on this page. Stopping.")
                break

            for url, card_lines in cards.items():
                if len(rows) >= MAX_LISTINGS:
                    break
                if url in seen:
                    continue
                seen.add(url)

                try:
                    detail = parse_detail_rooms(driver, url)
                except RuntimeError:
                    driver = restart_browser(driver)
                    detail = None

                if detail is None:
                    # Not saved, so the next run will try this listing again.
                    seen.discard(url)
                    print("  Skipped (will retry on next run)")
                    polite_sleep()
                    continue

                row = build_row(url, card_lines, detail)
                rows.append(row)
                save_csv(rows)     # save after every listing
                print(f"  [{len(rows)}] {row['price_raw']} | {row['location']} | {row['title']}")
                polite_sleep()

            print(f"Saved {len(rows)} rows so far")
            polite_sleep()
    finally:
        try:
            driver.quit()
        except Exception:
            pass
        print("\nBrowser closed. Done.")


if __name__ == "__main__":
    main()