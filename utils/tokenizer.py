class SimpleTokenizer:
    def __init__(self):
        self.vocab = {}
        self.ids_to_tokens = []
        
    def train(self, text, vocab_size = None):
        # Simple word-level tokenizer
        words = text.split()
        word_counts = {}
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
            
        # Sort by frequency and take top vocab_size words
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        # if len(sorted_words) > vocab_size:
        #     sorted_words = sorted_words[:vocab_size]
            
        # Build vocab
        self.vocab = {word: idx for idx, (word, _) in enumerate(sorted_words)}
        self.ids_to_tokens = [word for word, _ in sorted_words]
        
        # Add special tokens
        self.vocab['<unk>'] = len(self.vocab)
        self.ids_to_tokens.append('<unk>')
        self.vocab['<pad>'] = len(self.vocab)
        self.ids_to_tokens.append('<pad>')
        
    def encode(self, text):
        words = text.split()
        return [self.vocab.get(word, self.vocab['<unk>']) for word in words]
    
    def decode(self, ids):
        return ' '.join([self.ids_to_tokens[id] for id in ids])
    

import re

class CustomTokenizer:
    """
    A custom tokenizer class for text data, specifically designed to handle
    '<ENDOFTEXT>' as a special token and perform basic word-level tokenization.
    It includes methods for building a vocabulary, encoding text to token IDs,
    and decoding token IDs back to text.
    """
    def __init__(self):
        """
        Initializes the tokenizer with predefined special tokens and their IDs.
        """
        self.word_to_id = {}  # Maps words (strings) to integer IDs
        self.id_to_word = {}  # Maps integer IDs back to words (strings)
        self.vocab_size = 0   # Keeps track of the total number of unique tokens

        # Define special tokens and their reserved IDs.
        # These IDs are fixed and will not be reassigned to regular words.
        self.special_tokens = {
            '<PAD>': 0,         # Padding token for sequence alignment in models
            '<UNK>': 1,         # Unknown token for out-of-vocabulary words
            '<ENDOFTEXT>': 2,   # Delimiter for marking the end of a story
        }

        # Initialize the vocabulary with these special tokens.
        for token, idx in self.special_tokens.items():
            self.word_to_id[token] = idx
            self.id_to_word[idx] = token
        self.vocab_size = len(self.special_tokens) # Regular word IDs will start after these.

    def _normalize_text(self, text):
        """
        Normalizes the input text by:
        1. Converting it to lowercase.
        2. Ensuring '<ENDOFTEXT>' is treated as a distinct token by surrounding it with spaces.
        3. Adding spaces around common punctuation marks for easier word splitting.
        4. Replacing multiple spaces with a single space.
        """
        # Convert the entire text to lowercase to ensure consistency
        text = text.lower()

        # Temporarily replace '<endoftext>' with a unique placeholder.
        # This prevents the punctuation regex from splitting it,
        # ensuring it's treated as a single, atomic token.
        text = text.replace('<ENDOFTEXT>', 'special_endoftext_token')

        # Add spaces around common punctuation marks.
        # This helps in separating punctuation as individual tokens or attaching them consistently.
        # Example: "shirt." becomes "shirt ."
        text = re.sub(r'([.,!?;:\"()])', r' \1 ', text)

        # Replace any sequence of whitespace characters with a single space and strip
        # leading/trailing whitespace.
        text = re.sub(r'\s+', ' ', text).strip()

        # Restore the original '<ENDOFTEXT>' token from its placeholder.
        text = text.replace('special_endoftext_token', '<ENDOFTEXT>')
        return text

    def build_vocab(self, corpus_text):
        """
        Builds the vocabulary from a given corpus text.
        It identifies all unique words (after normalization) and assigns them
        unique integer IDs. The function assumes `corpus_text` might contain
        multiple stories separated by the '<ENDOFTEXT>' token.
        """
        # Normalize the entire corpus first to ensure consistent tokenization for vocabulary building.
        normalized_corpus = self._normalize_text(corpus_text)

        # Split the normalized corpus into individual words.
        # This will automatically include '<ENDOFTEXT>' as a word if it's present in the text.
        words = normalized_corpus.split()

        # Iterate through the words and add any new, unique words to the vocabulary.
        # Special tokens are skipped because they are already added during initialization.
        for word in words:
            if word not in self.word_to_id:
                self.word_to_id[word] = self.vocab_size
                self.id_to_word[self.vocab_size] = word
                self.vocab_size += 1

    def encode(self, text):
        """
        Converts a single text string (e.g., a story) into a list of integer token IDs.
        Words not found in the vocabulary will be mapped to the ID of the `<UNK>` token.
        """
        # Normalize the input text for consistent encoding.
        normalized_text = self._normalize_text(text)
        words = normalized_text.split(" ")
        encoded_tokens = []
        for word in words:
            # Use .get() with the `<UNK>` token's ID as a default value.
            # This handles any words that were not present during `build_vocab`.
            encoded_tokens.append(self.word_to_id.get(word, self.special_tokens['<UNK>']))
        return encoded_tokens

    def decode(self, token_ids):
        """
        Converts a list of integer token IDs back into a human-readable text string.
        """
        decoded_words = []
        for token_id in token_ids:
            # Retrieve the word string for each ID. If an ID is somehow not found
            # (which should ideally not happen if `encode` was used), default to '<UNK>'.
            decoded_words.append(self.id_to_word.get(token_id, '<UNK>'))

        # Join the words back into a single string.
        decoded_string = " ".join(decoded_words)

        # Post-processing to clean up spacing around special tokens and punctuation.
        # This makes the decoded text look more natural.
        decoded_string = decoded_string.replace(' <endoftext>', '<ENDOFTEXT>') # Remove space before <ENDOFTEXT>
        decoded_string = decoded_string.replace('<endoftext> ', '<ENDOFTEXT>') # Handle cases where <ENDOFTEXT> might have a trailing space
        decoded_string = decoded_string.replace(' .', '.').replace(' ,', ',').replace(' !', '!').replace(' ?', '?')
        decoded_string = decoded_string.replace(' :', ':').replace(' ;', ';').replace(' )', ')').replace('( ', '(')
        decoded_string = decoded_string.replace(' "', '"').replace('" ', '"') # Handle quotes

        return decoded_string.strip() # Remove any remaining leading/trailing whitespace

    def get_vocab_size(self):
        """Returns the total number of unique tokens in the vocabulary."""
        return self.vocab_size

    def get_word_to_id(self):
        """Returns the word-to-ID mapping dictionary."""
        return self.word_to_id

    def get_id_to_word(self):
        """Returns the ID-to-word mapping dictionary."""
        return self.id_to_word

# --- Example Usage ---

# The raw text data provided by the user.
# raw_text_data = """One day, a little girl named Lily found a needle in her room. She knew it was difficult to play with it because it was sharp. Lily wanted to share the needle with her mom, so she could sew a button on her shirt.Lily went to her mom and said, "Mom, I found this needle. Can you share it with me and sew my shirt?" Her mom smiled and said, "Yes, Lily, we can share the needle and fix your shirt."Together, they shared the needle and sewed the button on Lily's shirt. It was not difficult for them because they were sharing and helping each other. After they finished, Lily thanked her mom for sharing the needle and fixing her shirt. They both felt happy because they had shared and worked together.<ENDOFTEXT>
# Once upon a time, there was a little car named Beep. Beep loved to go fast and play in the sun. Beep was a healthy car because he always had good fuel. Good fuel made Beep happy and strong.One day, Beep was driving in the park when he saw a big tree. The tree had many leaves that were falling. Beep liked how the leaves fall and wanted to play with them. Beep drove under the tree and watched the leaves fall on him. He laughed and beeped his horn.Beep played with the falling leaves all day. When it was time to go home, Beep knew he needed more fuel. He went to the fuel place and got more healthy fuel. Now, Beep was ready to go fast and play again the next day. And Beep lived happily ever after.<ENDOFTEXT>
# One day, a little fish named Fin was swimming near the shore. He saw a big crab and wanted to be friends. "Hi, I am Fin. Do you want to play?" asked the little fish. The crab looked at Fin and said, "No, I don't want to play. I am cold and I don't feel fine."Fin felt sad but wanted to help the crab feel better. He swam away and thought of a plan. He remembered that the sun could make things warm. So, Fin swam to the top of the water and called to the sun, "Please, sun, help my new friend feel fine and not freeze!"The sun heard Fin's call and shone its warm light on the shore. The crab started to feel better and not so cold. He saw Fin and said, "Thank you, little fish, for making me feel fine. I don't feel like I will freeze now. Let's play together!" And so, Fin and the crab played and became good friends.<ENDOFTEXT>
# Once upon a time, in a land full of trees, there was a little cherry tree. The cherry tree was very sad because it did not have any friends. All the other trees were big and strong, but the cherry tree was small and weak. The cherry tree was envious of the big trees.One day, the cherry tree felt a tickle in its branches. It was a little spring wind. The wind told the cherry tree not to be sad. The wind said, "You are special because you have sweet cherries that everyone loves." The cherry tree started to feel a little better.As time went on, the cherry tree grew more and more cherries. All the animals in the land came to eat the cherries and play under the cherry tree. The cherry tree was happy because it had many friends now. The cherry tree learned that being different can be a good thing. And they all lived happily ever after.<ENDOFTEXT>
# Once upon a time, there was a little girl named Lily. Lily liked to pretend she was a popular princess. She lived in a big castle with her best friends, a cat and a dog.One day, while playing in the castle, Lily found a big cobweb. The cobweb was in the way of her fun game. She wanted to get rid of it, but she was scared of the spider that lived there.Lily asked her friends, the cat and the dog, to help her. They all worked together to clean the cobweb. The spider was sad, but it found a new home outside. Lily, the cat, and the dog were happy they could play without the cobweb in the way. And they all lived happily ever after.<ENDOFTEXT>
# """

# # 1. Instantiate the tokenizer
# tokenizer = CustomTokenizer()

# # 2. Build the vocabulary from the entire raw text corpus
# # This processes all words and special tokens like <ENDOFTEXT>
# tokenizer.build_vocab(raw_text_data)

# print(f"Total Vocabulary Size: {tokenizer.get_vocab_size()}")
# print("\n--- Sample Word to ID mapping (first 10 entries) ---")
# # Display a few entries from the word-to-ID dictionary
# sample_words = list(tokenizer.get_word_to_id().items())[:10]
# for word, idx in sample_words:
#     print(f"'{word}': {idx}")

# print("\n--- Encoding and Decoding the First Story ---")
# # To encode individual stories, first split the raw text into a list of stories
# stories = [s.strip() for s in raw_text_data.split('<ENDOFTEXT>') if s.strip()]

# # Take the first story, remembering to re-add the <ENDOFTEXT> token if you want it encoded
# # as part of the story's token sequence for your GPT model.
# first_story_text_for_encoding = stories[0] + '<ENDOFTEXT>'
# print(f"Original Text (First Story): {first_story_text_for_encoding}")

# # Encode the text into a list of integer IDs
# encoded_first_story = tokenizer.encode(first_story_text_for_encoding)
# print(f"Encoded IDs: {encoded_first_story}")

# # Decode the integer IDs back into text
# decoded_first_story = tokenizer.decode(encoded_first_story)
# print(f"Decoded Text: {decoded_first_story}")

# print("\n--- Testing Unknown Word Handling ---")
# unknown_text_example = "This is a brand new, unheard-of word that was not in the original corpus. Also, a <ENDOFTEXT>."
# print(f"Original Text with Unknown Word: {unknown_text_example}")

# encoded_unknown_example = tokenizer.encode(unknown_text_example)
# print(f"Encoded IDs (with <UNK> token): {encoded_unknown_example}")

# decoded_unknown_example = tokenizer.decode(encoded_unknown_example)
# print(f"Decoded Text (with <UNK> string): {decoded_unknown_example}")

# print("\n--- Decoding a sequence ending with <ENDOFTEXT> ---")
# # Simulate a sequence that a GPT model might generate ending a story
# test_sequence_ids = tokenizer.encode("The end of a short story.") + [tokenizer.special_tokens['<ENDOFTEXT>']]
# print(f"Test Sequence IDs: {test_sequence_ids}")
# decoded_test_sequence = tokenizer.decode(test_sequence_ids)
# print(f"Decoded Test Sequence: {decoded_test_sequence}")
