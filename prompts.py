coding = (
    "You are reviewing a Python program that reads many files and counts the words. "
    "The program has to work on a laptop without loading the entire dataset into memory. "
    "Explain why processing one line at a time helps, and include a short code example.\n"
    "Answer: The main advantage of streaming is"
)
long_prompt = (
    "Read the following code and explain how to speed up processing many files.\n"
    "```python\nfrom collections import Counter\nfrom pathlib import Path\n\n"
    "def words(path):\n    result = Counter()\n    with open(path, encoding='utf8') as f:\n"
    "        for line in f:\n            result.update(line.lower().split())\n    return result\n\n"
    "def main(root):\n    total = Counter()\n    for path in Path(root).rglob('*.txt'):\n"
    "        if path.is_file():\n            total.update(words(path))\n"
    "    for word, count in total.most_common(10):\n        print(word, count)\n\n"
    "if __name__ == '__main__':\n    main('data')\n```\n"
    "Each file is independent and fits in memory but the complete corpus does not. "
    "We receive a few new files every day. Existing files are sometimes renamed or deleted. "
    "Keep the same output when counts tie. Avoid scanning files twice and preserve case folding. "
    "Explain why a cache helps, when it becomes invalid, and what tests you would write. "
    "Assume a local SSD and four CPU cores. No third-party libraries are allowed.\n"
    "What is the first change you would make?\n"
)
