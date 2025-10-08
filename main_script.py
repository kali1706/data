import os
import re
import requests
import pandas as pd
from bs4 import BeautifulSoup
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
import logging

# --- Setup ---
# Configure logging to display progress and potential issues.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Download NLTK data if not already present. This is for tokenization.
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    logging.info("Downloading NLTK's 'punkt' model...")
    nltk.download('punkt')
    logging.info("'punkt' model downloaded successfully.")

# --- Helper Functions ---

def count_syllables(word):
    """
    Counts the number of syllables in a word.
    Handles exceptions for words ending in "es" or "ed".
    """
    word = word.lower()
    # Exceptions for words ending with "es" or "ed"
    if word.endswith(('es', 'ed')):
        return 0
    
    # Count vowels (a, e, i, o, u)
    vowels = "aeiou"
    syllable_count = 0
    # A simple heuristic: count groups of consecutive vowels as one syllable.
    # This is a simplification but works for many cases.
    if len(word) > 0 and word[0] in vowels:
        syllable_count += 1
    for i in range(1, len(word)):
        if word[i] in vowels and word[i-1] not in vowels:
            syllable_count += 1
            
    return syllable_count if syllable_count > 0 else 1


# --- Core Functions ---

def extract_article_text(url, url_id, output_dir):
    """
    Extracts the title and text from a given URL and saves it to a file.
    Args:
        url (str): The URL of the article.
        url_id (str): The ID of the URL, used for the filename.
        output_dir (str): The directory to save the extracted text file.
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers)
        response.raise_for_status()  # Will raise an HTTPError for bad responses (4xx or 5xx)

        soup = BeautifulSoup(response.content, 'html.parser')

        # Find the article title - common tags are <h1>
        title_element = soup.find('h1')
        title = title_element.get_text(strip=True) if title_element else ""

        # Find the article content - based on inspection of blackcoffer.com articles
        # The main content seems to be in a div with class 'td-post-content' or similar structures.
        content_element = soup.find('div', class_='td-post-content') or \
                          soup.find('div', class_='tdb-block-inner')
        
        if not content_element:
            logging.warning(f"Could not find main content for URL_ID: {url_id}. The page structure might have changed.")
            article_text = ""
        else:
            # Extract text from all paragraphs within the content element
            paragraphs = content_element.find_all('p')
            article_text = "\n".join([p.get_text(strip=True) for p in paragraphs])

        full_text = f"{title}\n\n{article_text}"

        # Save the extracted text to a file
        output_path = os.path.join(output_dir, f"{url_id}.txt")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(full_text)
        
        logging.info(f"Successfully extracted and saved text for URL_ID: {url_id}")

    except requests.exceptions.RequestException as e:
        logging.error(f"Failed to fetch URL {url} for URL_ID {url_id}: {e}")
    except Exception as e:
        logging.error(f"An unexpected error occurred while processing URL_ID {url_id}: {e}")


def load_stop_words(stop_words_dir):
    """
    Loads all stop words from text files in a specified directory.
    """
    stop_words = set()
    for filename in os.listdir(stop_words_dir):
        if filename.endswith(".txt"):
            with open(os.path.join(stop_words_dir, filename), 'r', encoding='ISO-8859-1') as f:
                # Read words, strip whitespace, and convert to lower case
                words = [word.strip().lower() for word in f.readlines()]
                stop_words.update(words)
    return stop_words


def analyze_text(file_path, stop_words, positive_words, negative_words):
    """
    Performs text analysis on a given text file and computes various metrics.
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        logging.error(f"Analysis failed: File not found at {file_path}")
        return {}

    # Tokenize text into words and sentences
    sentences = sent_tokenize(text)
    words = word_tokenize(text.lower())

    # --- Cleaning ---
    # Remove punctuation and stop words
    cleaned_words = [word for word in words if word.isalnum() and word not in stop_words]
    
    # --- Sentimental Analysis ---
    positive_score = sum(1 for word in cleaned_words if word in positive_words)
    negative_score = sum(1 for word in cleaned_words if word in negative_words)

    # Polarity Score
    denominator = positive_score + negative_score + 0.000001
    polarity_score = (positive_score - negative_score) / denominator

    # Subjectivity Score
    denominator_subj = len(cleaned_words) + 0.000001
    subjectivity_score = (positive_score + negative_score) / denominator_subj

    # --- Readability and Word Analysis ---
    word_count = len(cleaned_words)
    sentence_count = len(sentences)
    
    if sentence_count == 0:
        avg_sentence_length = 0
    else:
        avg_sentence_length = len(words) / sentence_count # Based on all words before cleaning

    complex_word_count = sum(1 for word in cleaned_words if count_syllables(word) > 2)
    
    if word_count == 0:
        percentage_of_complex_words = 0
        avg_word_length = 0
    else:
        percentage_of_complex_words = complex_word_count / word_count
        # Calculate average word length from cleaned words
        avg_word_length = sum(len(word) for word in cleaned_words) / word_count

    # Fog Index
    fog_index = 0.4 * (avg_sentence_length + percentage_of_complex_words)
    
    # Syllable per word (average)
    syllable_per_word = sum(count_syllables(word) for word in cleaned_words) / word_count if word_count > 0 else 0

    # Personal Pronouns
    # Regex to find "I", "we", "my", "ours", and "us" but not "US" as a country
    personal_pronouns = len(re.findall(r'\b(I|we|my|ours|us)\b', text, re.IGNORECASE))


    # Compile results into a dictionary
    analysis_results = {
        'POSITIVE SCORE': positive_score,
        'NEGATIVE SCORE': negative_score,
        'POLARITY SCORE': polarity_score,
        'SUBJECTIVITY SCORE': subjectivity_score,
        'AVG SENTENCE LENGTH': avg_sentence_length,
        'PERCENTAGE OF COMPLEX WORDS': percentage_of_complex_words,
        'FOG INDEX': fog_index,
        'AVG NUMBER OF WORDS PER SENTENCE': avg_sentence_length, # Same as AVG SENTENCE LENGTH
        'COMPLEX WORD COUNT': complex_word_count,
        'WORD COUNT': word_count,
        'SYLLABLE PER WORD': syllable_per_word,
        'PERSONAL PRONOUNS': personal_pronouns,
        'AVG WORD LENGTH': avg_word_length
    }

    return analysis_results


# --- Main Execution ---
def main():
    """
    Main function to orchestrate the data extraction and analysis process.
    """
    # Define file and directory paths
    input_file = 'Input.xlsx'
    output_dir = 'extracted_articles'
    stop_words_dir = 'StopWords'
    master_dict_dir = 'MasterDictionary'
    
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # --- 1. Load Resources ---
    logging.info("Loading stop words and master dictionary...")
    stop_words = load_stop_words(stop_words_dir)
    
    with open(os.path.join(master_dict_dir, 'positive-words.txt'), 'r') as f:
        positive_words = {word.strip().lower() for word in f if word.strip().lower() not in stop_words}

    with open(os.path.join(master_dict_dir, 'negative-words.txt'), 'r', encoding='ISO-8859-1') as f:
        negative_words = {word.strip().lower() for word in f if word.strip().lower() not in stop_words}
    logging.info("Resources loaded successfully.")

    # --- 2. Data Extraction ---
    logging.info(f"Reading input URLs from {input_file}...")
    try:
        input_df = pd.read_excel(input_file)
    except FileNotFoundError:
        logging.error(f"ERROR: Input file '{input_file}' not found. Please make sure it's in the same directory.")
        return
    except Exception as e:
        logging.error(f"Error reading Excel file: {e}")
        return

    logging.info("Starting data extraction...")
    for index, row in input_df.iterrows():
        # Ensure URL_ID is treated as a string to avoid floating point issues from Excel
        url_id = str(row['URL_ID']).split('.')[0] 
        url = row['URL']
        extract_article_text(url, url_id, output_dir)
    logging.info("Data extraction completed.")

    # --- 3. Text Analysis ---
    logging.info("Starting text analysis...")
    results = []
    for index, row in input_df.iterrows():
        url_id = str(row['URL_ID']).split('.')[0]
        file_path = os.path.join(output_dir, f"{url_id}.txt")
        
        if os.path.exists(file_path):
            analysis_data = analyze_text(file_path, stop_words, positive_words, negative_words)
            # Add URL_ID and URL to the analysis results for merging
            analysis_data['URL_ID'] = row['URL_ID']
            analysis_data['URL'] = row['URL']
            results.append(analysis_data)
            logging.info(f"Analysis complete for URL_ID: {url_id}")
        else:
            logging.warning(f"Skipping analysis for URL_ID {url_id} as extracted text file was not found.")

    logging.info("Text analysis completed.")

    # --- 4. Generate Output ---
    logging.info("Generating final output file...")
    output_df = pd.DataFrame(results)

    # Merge with original input to keep all rows and fill missing analysis with 0
    final_df = pd.merge(input_df, output_df, on=['URL_ID', 'URL'], how='left')
    final_df.fillna(0, inplace=True) # Fill any rows that failed analysis with 0

    # Ensure columns are in the correct order as specified
    output_columns = [
        'URL_ID', 'URL', 'POSITIVE SCORE', 'NEGATIVE SCORE', 'POLARITY SCORE',
        'SUBJECTIVITY SCORE', 'AVG SENTENCE LENGTH', 'PERCENTAGE OF COMPLEX WORDS',
        'FOG INDEX', 'AVG NUMBER OF WORDS PER SENTENCE', 'COMPLEX WORD COUNT',
        'WORD COUNT', 'SYLLABLE PER WORD', 'PERSONAL PRONOUNS', 'AVG WORD LENGTH'
    ]
    final_df = final_df[output_columns]

    # Save to Excel
    output_file_path = 'Output_Data_Structure.xlsx'
    final_df.to_excel(output_file_path, index=False)
    logging.info(f"Successfully generated output file: {output_file_path}")


if __name__ == "__main__":
    main()