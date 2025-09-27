import requests
import json

# Parameters
offset = 0
length = 100  # Number of rows to fetch per request
output_file = "tiny_stories.txt"

url = f"https://datasets-server.huggingface.co/rows?dataset=roneneldan%2FTinyStories&config=default&split=train&offset={offset}&length={length}"

# Fetch data
response = requests.get(url)
if response.status_code != 200:
    raise Exception(f"Request failed: {response.status_code}")

data = response.json()

# Extract stories
stories = [row["row"]["text"] for row in data.get("rows", [])]

# Save to file
with open(output_file, "w", encoding="utf-8") as f:
    for story in stories:
        f.write(story.strip() + "\n\n")

print(f"Saved {len(stories)} stories to {output_file}")
