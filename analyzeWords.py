#%%
import re
import string
import pandas as pd

#%% analyzeWords profiles a Series of words and returns a dictionary.
#   Regular expressions (re) are used for letter_counts, oo_count, and oo_words.

def analyzeWords(words):

    # Make sure we are working with strings (and skip any missing values)
    words = words.dropna().astype(str).str.lower()

    # letter_counts* - count of words beginning with each letter. The ^ means the
    # letter must be at the beginning of the word; IGNORECASE catches 'Apple' and 'apple'.
    letter_counts = {}
    for letter in string.ascii_lowercase:
        letter_counts[letter] = sum([bool(re.search('^' + letter, w, re.IGNORECASE)) for w in words])

    # max_char - number of characters in the longest word
    lengths = words.str.len()
    max_char = int(lengths.max())

    # size_counts - number of words with 1, 2, 3, ..., max_char characters
    size_counts = {}
    for n in range(1, max_char + 1):
        size_counts[n] = int(sum(lengths == n))

    # oo_count* and oo_words* - words containing a double-o. Build a logical
    # index from the regex matches and use it to pull the words out of the Series.
    oo_idx = [bool(re.search('oo', w, re.IGNORECASE)) for w in words]
    oo_words = words[oo_idx]
    oo_count = int(sum(oo_idx))

    # words_6plus and words_6plus_count - words with 6 or more letters
    words_6plus = words[lengths >= 6]
    words_6plus_count = len(words_6plus)

    return {'letter_counts': letter_counts,
            'max_char': max_char,
            'size_counts': size_counts,
            'oo_count': oo_count,
            'oo_words': oo_words,
            'words_6plus': words_6plus,
            'words_6plus_count': words_6plus_count}


#%%

if __name__ == '__main__':

    words = pd.read_csv('./words.csv')['x']
    print(f'Number of words: {len(words)}')
    print(words.head())

    aw = analyzeWords(words)

#%% letter_counts - words beginning with each letter

if __name__ == '__main__':
    print('letter_counts:')
    for letter, count in aw['letter_counts'].items():
        print(f'{letter}: {count}')

#%% max_char - characters in the longest word

if __name__ == '__main__':
    print(f"max_char: {aw['max_char']}")

    # Show the actual longest word(s). We use a logical index to pull
    # out every word whose length equals max_char.
    longest = words[words.str.len() == aw['max_char']]
    print(f'longest word(s): {list(longest)}')
#%% size_counts - words with 1, 2, ..., max_char characters

if __name__ == '__main__':
    print('size_counts:')
    for size, count in aw['size_counts'].items():
        print(f'{size} characters: {count}')

#%% oo_count and oo_words - words containing a double-o

if __name__ == '__main__':
    print(f"oo_count: {aw['oo_count']}")
    print('oo_words:')
    print(aw['oo_words'])

#%% words_6plus_count and words_6plus - words with 6 or more letters

if __name__ == '__main__':
    print(f"words_6plus_count: {aw['words_6plus_count']}")
    print('words_6plus:')
    print(aw['words_6plus'])
