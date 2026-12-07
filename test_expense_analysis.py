import tempfile
import unittest
from pathlib import Path
import pandas as pd
from expense_analysis import clean_expenses

class ExpenseCleaningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input_path = self.root / "input.csv"
        self.output_path = self.root / "clean.csv"

    def tearDown(self):
        self.temp.cleanup()

    def write_data(self, rows):
        pd.DataFrame(rows, columns=["Expense_ID", "Date", "Category", "Description", "Amount"]).to_csv(
            self.input_path, index=False
        )

    def test_normal_cleaning_and_duplicate_removal(self):
        self.write_data([
            ["1", "2026-01-01", "food ", "Lunch", 100],
            ["2", "2026-01-01", "Food", "Lunch", 100],
            ["3", "2026-01-02", "Travel", "Bus", 30],
        ])
        clean, report = clean_expenses(self.input_path, self.output_path)
        self.assertEqual(len(clean), 2)
        self.assertEqual(report["duplicates_removed"], 1)
        self.assertIn("Food", clean["Category"].tolist())

    def test_missing_category_and_amount_imputation(self):
        self.write_data([
            ["1", "2026-01-01", None, "Item A", 100],
            ["2", "2026-01-02", "Food", "Item B", None],
            ["3", "2026-01-03", "Travel", "Item C", 300],
        ])
        clean, report = clean_expenses(self.input_path, self.output_path)
        self.assertIn("Uncategorized", clean["Category"].tolist())
        self.assertEqual(report["missing_amounts_imputed"], 1)
        imputed = clean.loc[clean["Description"] == "Item B", "Amount"].iloc[0]
        self.assertEqual(float(imputed), 200.0)

    def test_boundary_zero_is_kept_negative_is_removed(self):
        self.write_data([
            ["1", "2026-01-01", "Food", "Zero", 0],
            ["2", "2026-01-02", "Food", "Negative", -1],
            ["3", "2026-01-03", "Food", "Positive", 10],
        ])
        clean, report = clean_expenses(self.input_path, self.output_path)
        self.assertIn("Zero", clean["Description"].tolist())
        self.assertNotIn("Negative", clean["Description"].tolist())
        self.assertEqual(report["negative_amount_records_removed"], 1)

    def test_boundary_invalid_date_is_removed(self):
        self.write_data([
            ["1", "not-a-date", "Food", "Bad date", 50],
            ["2", "2026-01-02", "Food", "Good date", 60],
        ])
        clean, report = clean_expenses(self.input_path, self.output_path)
        self.assertEqual(len(clean), 1)
        self.assertEqual(report["invalid_or_missing_dates_removed"], 1)

if __name__ == "__main__":
    unittest.main()
