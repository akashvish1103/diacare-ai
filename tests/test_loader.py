import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from src.document_loader import load_pdf

pdf_path = r"C:\Users\Akash Vishwakarma\Downloads\example.pdf"

pages = load_pdf(pdf_path)

print("Total pages:", len(pages))

for page in pages:
    print("\nPage:", page["page_number"])
    print(page["text"][:500])



from pathlib import Path
import pymupdf

project_root = Path(__file__).resolve().parents[1]
pdf_folder = project_root / "data" / "source_pdfs"

print("\n========== TABLE EXTRACTION TEST ==========")

for pdf_path in sorted(pdf_folder.glob("*.pdf")):

    print(f"\nPDF: {pdf_path.name}")

    document = pymupdf.open(pdf_path)
    tables_found = 0

    for page_number, page in enumerate(document, start=1):

        try:
            table_finder = page.find_tables()
            tables = table_finder.tables

            for table_number, table in enumerate(tables, start=1):

                tables_found += 1

                print(
                    f"\nTable {table_number} | Page {page_number}"
                )

                extracted_data = table.extract()

                for row in extracted_data:
                    print(row)

        except AttributeError:
            print(
                "\nYour PyMuPDF version does not support "
                "find_tables()."
            )
            break

    if tables_found == 0:
        print("No tables detected.")

    else:
        print(f"\nTotal tables detected: {tables_found}")

    document.close()
