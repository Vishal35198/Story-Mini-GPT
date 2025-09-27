from utils.tokenizer import CustomTokenizer


def get_stories_from_file(filepath):
    """
    Reads a text file and converts it into a list of stories,
    where each story is separated by three paragraphs or line breaks.

    Args:
        filepath (str): The path to the text file containing the stories.

    Returns:
        list: A list of strings, where each string is a complete story.
    """
    with open(filepath, 'r', encoding='utf-8') as file:
        content = file.read()

    # Split the content by two or more newlines to handle paragraph and story breaks
    paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]

    stories = []
    current_story_paragraphs = []
    paragraph_count = 0

    for paragraph in paragraphs:
        current_story_paragraphs.append(paragraph)
        paragraph_count += 1

        # Check if 3 paragraphs have passed or if it's potentially a new story
        # This handles the "every 3rd paragraph is a new story" rule
        # and also considers the implicit story separation by line breaks
        if paragraph_count % 3 == 0 or (paragraph_count < len(paragraphs) and not paragraphs[paragraph_count].strip()):
            stories.append("".join(current_story_paragraphs))
            current_story_paragraphs = []
            paragraph_count = 0 # Reset paragraph count for the new story

    # Add any remaining paragraphs as a story
    if current_story_paragraphs:
        stories.append("".join(current_story_paragraphs))

    # Further refine stories to ensure genuine story separation.
    # The previous logic helps, but an extra pass to remove any empty stories
    # and re-split if paragraphs were unintentionally combined due to multiple newlines
    # within a "logical" paragraph.
    cleaned_stories = []
    for story in stories:
        # If there are truly large gaps (multiple newlines), they might lead to empty strings.
        # This split helps handle cases where the initial split was too aggressive
        # and combined content that should be separate stories.
        sub_stories = [s.strip() for s in story.split('\n\n\n') if s.strip()]
        cleaned_stories.extend(sub_stories)

    return [s for s in cleaned_stories if s] # Filter out any empty strings


# Assuming your file is named 'stories.txt' and is in the same directory as your script
# file_path = 'tiny_stories.txt'
# list_of_stories = get_stories_from_file(file_path)

# # # You can now access your stories:
# # for i, story in enumerate(list_of_stories[:5]):
# #     story = story + "<ENDOFTEXT>"
# #     print(story)
# def build_corpus(stories):
#     """build a text cortpus from the stories with <ENDOFTEXT>"""
#     corpus = ""
#     for story in stories:
#         corpus += story
#     return corpus
        
# from utils.tokenizer import CustomTokenizer

# corpus = build_corpus(list_of_stories)

# with open("corpus.txt" ,'w') as file:
#     file.write(corpus)
    
with open("corpus.txt" ,'r') as file:
    data = file.read()
    
tokenizer = CustomTokenizer()
tokenizer.build_vocab(data)
print(f"vocab size is {tokenizer.get_vocab_size()}")

# sample_story = list_of_stories[0]
# tokenizer = CustomTokenizer()
# tokenizer.build_vocab(corpus)
# encoded_story = tokenizer.encode(sample_story)
# decoded_story = tokenizer.decode(encoded_story)
# print(encoded_story)
# print(decoded_story)
# import torch

# from utils.tokenizer import CustomTokenizer
# from utils.data_loader import read_from_file,TextDataset,get_data_loader
# from utils.config import load_config,merge_configs

# base_config = load_config('configs/tiny_model.yaml')
# train_config = load_config('configs/tiny_train.yaml')
# config = merge_configs(base_config, train_config)

# tokenizer = CustomTokenizer()
# corpus = read_from_file("corpus.txt")

# print(f"The length of the before tokenization of corpus is {len(corpus)}")

# tokenizer.build_vocab(corpus)
# encoded_text = tokenizer.encode(corpus)
# decoded_text = tokenizer.decode(encoded_text)
# print(f"The length of the courpus build from tokenization is {len(decoded_text)}")
# print(f"Lost words are {len(corpus) - (len(decoded_text))}")
# encoded_text = torch.tensor(encoded_text)
# # dataset = TextDataset(encoded_text,256)

# # train_loader = get_data_loader(encoded_text,config)

# # for x,y in train_loader:
# #     print(f"X->{x.shape}")
# #     print(f"Y->{y.shape}")
# #     break