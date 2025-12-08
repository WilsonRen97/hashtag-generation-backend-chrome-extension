# write code to read a pdf file, extract text from it
# store all the text with hashtag in the front of it in a list
# then store the list in pickle file
import pickle


def extract_hashtags_from_pdf(pdf_path):
    from PyPDF2 import PdfReader
    import re

    hashtags = []
    reader = PdfReader(pdf_path)
    for page in reader.pages:
        text = page.extract_text()
        if text:
            # Find all words that start with #
            found_hashtags = re.findall(r'#\w+', text)
            # remove all duplicates
            found_hashtags = list(set(found_hashtags))
            # Add found hashtags to the list
            hashtags.extend(found_hashtags)

    # before storing, remove the # symbol
    hashtags = [tag[1:] for tag in hashtags]

    return hashtags


pdf_path = 'book.pdf'  # replace with your pdf file path
hashtags = extract_hashtags_from_pdf(pdf_path)

with open('hashtags.pkl', 'wb') as f:
    pickle.dump(hashtags, f)
print(f'Extracted {len(hashtags)} hashtags and saved to hashtags.pkl')
