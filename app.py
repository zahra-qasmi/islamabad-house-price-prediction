import os
import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "models", "best_model.pkl")
MARLA_SQFT = 272.25
KANAL_SQFT = 5445
UNITS = {"Marla": MARLA_SQFT, "Kanal": KANAL_SQFT, "Sq. Ft.": 1}

# Colors
BG = "#f2f5fa"
PRIMARY = "#1f4e79"
ACCENT = "#2e86de"
CARD = "#ffffff"
FIELD_BG = "#f0f3f8"
BORDER = "#d5dbe6"
TEXT = "#1d2433"
MUTED = "#7a8294"
RESULT_BG = "#e9f6ee"
RESULT_TEXT = "#1e7a46"

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
features = bundle["features"]
locations = sorted(c.replace("location_area_", "")
                   for c in features if c.startswith("location_area_"))


def format_pkr(amount):
    if amount >= 10_000_000:
        return f"PKR {amount / 10_000_000:.2f} Crore"
    return f"PKR {amount / 100_000:.2f} Lakh"


def predict_price(area_sqft, bedrooms, bathrooms, location):
    row = pd.DataFrame([{col: 0 for col in features}])
    row["area_sqft"] = area_sqft
    row["bedrooms"] = bedrooms
    row["bathrooms"] = bathrooms
    location_col = f"location_area_{location}"
    if location_col in row.columns:
        row[location_col] = 1
    log_price = model.predict(row[features])[0]
    return float(np.expm1(log_price))


class HouseApp:
    def __init__(self, root):
        self.root = root
        root.title("Islamabad House Price Estimator")
        root.configure(bg=BG)
        root.resizable(False, False)

        self.setup_styles(root)
        self.build_header(root)
        self.build_form(root)
        self.build_result(root)
        self.build_footer(root)

    def setup_styles(self, root):
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Card.TFrame", background=CARD)
        style.configure("Field.TLabel", background=CARD, foreground=TEXT,
                        font=("Segoe UI", 10))
        style.configure("Field.TEntry", fieldbackground=FIELD_BG, bordercolor=BORDER,
                        lightcolor=BORDER, darkcolor=BORDER, padding=6,
                        font=("Segoe UI", 10))
        style.configure("Field.TCombobox", fieldbackground=FIELD_BG, bordercolor=BORDER,
                        lightcolor=BORDER, darkcolor=BORDER, padding=5,
                        font=("Segoe UI", 10))
        style.configure("Accent.TButton", background=ACCENT, foreground="white",
                        font=("Segoe UI", 11, "bold"), padding=(24, 10), borderwidth=0)
        style.map("Accent.TButton",
                  background=[("active", PRIMARY), ("pressed", PRIMARY)])

    def build_header(self, root):
        header = tk.Frame(root, bg=PRIMARY)
        header.pack(fill="x")
        tk.Label(header, text="Islamabad House Price Estimator", bg=PRIMARY,
                 fg="white", font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=25, pady=(20, 2))
        tk.Label(header, text="Enter the property details to estimate its sale price",
                 bg=PRIMARY, fg="#c9d9ee", font=("Segoe UI", 9)).pack(anchor="w", padx=25, pady=(0, 18))

    def build_form(self, root):
        body = tk.Frame(root, bg=BG)
        body.pack(fill="x", padx=20, pady=20)

        card = ttk.Frame(body, style="Card.TFrame", padding=24)
        card.pack(fill="x")
        card.columnconfigure(1, weight=1)

        # Area and unit
        self.label(card, "Area", 0)
        self.area_entry = ttk.Entry(card, style="Field.TEntry", width=14)
        self.area_entry.insert(0, "5")
        self.area_entry.grid(row=0, column=1, sticky="ew", pady=8)
        self.unit_box = ttk.Combobox(card, values=list(UNITS.keys()), state="readonly",
                                     style="Field.TCombobox", width=10)
        self.unit_box.set("Marla")
        self.unit_box.grid(row=0, column=2, padx=(10, 0), pady=8)

        # Bedrooms
        self.label(card, "Bedrooms", 1)
        self.bed_entry = ttk.Entry(card, style="Field.TEntry", width=14)
        self.bed_entry.insert(0, "3")
        self.bed_entry.grid(row=1, column=1, columnspan=2, sticky="ew", pady=8)

        # Bathrooms
        self.label(card, "Bathrooms", 2)
        self.bath_entry = ttk.Entry(card, style="Field.TEntry", width=14)
        self.bath_entry.insert(0, "3")
        self.bath_entry.grid(row=2, column=1, columnspan=2, sticky="ew", pady=8)

        # Location
        self.label(card, "Location", 3)
        self.location_box = ttk.Combobox(card, values=locations, state="readonly",
                                         style="Field.TCombobox", width=30)
        self.location_box.set(locations[0])
        self.location_box.grid(row=3, column=1, columnspan=2, sticky="ew", pady=8)

        ttk.Button(card, text="Estimate Price", style="Accent.TButton",
                   command=self.estimate, cursor="hand2").grid(
            row=4, column=0, columnspan=3, pady=(18, 0))

    def label(self, parent, text, row):
        ttk.Label(parent, text=text, style="Field.TLabel").grid(
            row=row, column=0, sticky="w", padx=(0, 18), pady=8)

    def build_result(self, root):
        wrap = tk.Frame(root, bg=BG)
        wrap.pack(fill="x", padx=20, pady=(0, 10))
        self.result_box = tk.Frame(wrap, bg=CARD, highlightbackground=BORDER,
                                   highlightthickness=1)
        self.result_box.pack(fill="x")
        self.result_title = tk.Label(self.result_box, text="ESTIMATED PRICE", bg=CARD,
                                     fg=MUTED, font=("Segoe UI", 9, "bold"))
        self.result_title.pack(pady=(16, 2))
        self.result = tk.Label(self.result_box, text="Click Estimate Price to see the result",
                               bg=CARD, fg=MUTED, font=("Segoe UI", 12))
        self.result.pack(pady=(0, 6))
        self.result_detail = tk.Label(self.result_box, text="", bg=CARD, fg=MUTED,
                                      font=("Segoe UI", 9))
        self.result_detail.pack(pady=(0, 16))

    def build_footer(self, root):
        tk.Label(root, text="Rough estimate only. Typical error is about 17 million PKR.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(pady=(0, 14))

    def estimate(self):
        try:
            area = float(self.area_entry.get())
            bedrooms = int(self.bed_entry.get())
            bathrooms = int(self.bath_entry.get())
        except ValueError:
            messagebox.showerror("Invalid input",
                                 "Area must be a number. Bedrooms and bathrooms must be whole numbers.")
            return

        if area <= 0 or bedrooms < 0 or bathrooms < 0:
            messagebox.showerror("Invalid input", "Values must be positive.")
            return

        unit = self.unit_box.get()
        area_sqft = area * UNITS[unit]
        price = predict_price(area_sqft, bedrooms, bathrooms, self.location_box.get())

        self.result_box.config(bg=RESULT_BG, highlightbackground="#bfe3cc")
        self.result_title.config(bg=RESULT_BG, fg=RESULT_TEXT)
        self.result.config(text=format_pkr(price), bg=RESULT_BG, fg=RESULT_TEXT,
                           font=("Segoe UI", 20, "bold"))
        self.result_detail.config(
            text=f"{area:g} {unit}  |  {area_sqft:,.0f} sq ft  |  "
                 f"{bedrooms} bed, {bathrooms} bath  |  {self.location_box.get()}",
            bg=RESULT_BG, fg=RESULT_TEXT)


if __name__ == "__main__":
    root = tk.Tk()
    HouseApp(root)
    root.mainloop()