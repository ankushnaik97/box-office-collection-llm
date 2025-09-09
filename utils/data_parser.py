import re
import pandas as pd
from docx import Document

def parse_movie_data_from_docx(docx_path):
    doc = Document(docx_path)
    movies = []
    
    for table in doc.tables:
        for i, row in enumerate(table.rows):
            # Skip header rows (first few rows)
            if i < 2:  # Skip table headers
                continue
                
            cells = [cell.text.strip() for cell in row.cells]
            if len(cells) < 6:
                continue
                
            try:
                movie_name = cells[0]
                release_date = cells[1]
                
                # Extract numerical values from strings
                opening_day = extract_number(cells[2])
                opening_weekend = extract_number(cells[3])
                end_of_week1 = extract_number(cells[4])
                lifetime = extract_number(cells[5])
                
                # Skip rows with missing values
                if any(pd.isna(x) for x in [opening_day, opening_weekend, end_of_week1, lifetime]):
                    continue
                
                # Clean movie name (remove markdown links if present)
                if '[' in movie_name and ']' in movie_name:
                    movie_name = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', movie_name)
                
                movies.append({
                    'movie_name': movie_name,
                    'release_date': release_date,
                    'opening_day': opening_day,
                    'opening_weekend': opening_weekend,
                    'end_of_week1': end_of_week1,
                    'lifetime': lifetime
                })
            except (ValueError, IndexError):
                # Skip rows that can't be parsed
                continue
    
    return pd.DataFrame(movies)

def extract_number(text):
    # Extract the first number from text, handling various formats
    match = re.search(r'(\d+\.?\d*)', text.replace(',', ''))
    if match:
        return float(match.group(1))
    return None

# Alternative text-based parsing if needed
def parse_movie_data_from_text(text_data):
    movies = []
    lines = text_data.strip().split('\n')
    
    # Skip the header lines
    for line in lines[5:]:  # Skip the first 5 lines which are headers
        if line.startswith('+'):
            continue
            
        # Extract data using regex
        pattern = r'\|\s*(.*?)\s*\|\s*(\d{1,2}\s\w{3}\s\d{4})\s*\|\s*([\d.]+)\s*Cr\s*\|\s*([\d.]+)\s*Cr\s*\|\s*([\d.]+)\s*Cr\s*\|\s*([\d.]+)\s*Cr\s*\|'
        match = re.search(pattern, line)
        
        if match:
            movie_name = match.group(1).strip()
            release_date = match.group(2).strip()
            opening_day = float(match.group(3))
            opening_weekend = float(match.group(4))
            end_of_week1 = float(match.group(5))
            lifetime = float(match.group(6))
            
            # Clean movie name (remove markdown links if present)
            if '[' in movie_name and ']' in movie_name:
                movie_name = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', movie_name)
            
            movies.append({
                'movie_name': movie_name,
                'release_date': release_date,
                'opening_day': opening_day,
                'opening_weekend': opening_weekend,
                'end_of_week1': end_of_week1,
                'lifetime': lifetime
            })
    
    return pd.DataFrame(movies)

# Sample usage
if __name__ == "__main__":
    # Try to parse from DOCX first
    try:
        df = parse_movie_data_from_docx('../data/movies-data.docx')
        print(f"Parsed {len(df)} movies from DOCX file")
    except Exception as e:
        print(f"Error parsing DOCX: {e}")
        # Fall back to text parsing
        try:
            with open('../data/movies-data.txt', 'r', encoding='utf-8') as file:
                text_data = file.read()
            df = parse_movie_data_from_text(text_data)
            print(f"Parsed {len(df)} movies from text file")
        except Exception as e2:
            print(f"Error parsing text file: {e2}")
            raise Exception("Could not parse movie data from either DOCX or text file")
    
    df.to_csv('../data/movies-data.csv', index=False)
    print(f"Saved {len(df)} movies to CSV")