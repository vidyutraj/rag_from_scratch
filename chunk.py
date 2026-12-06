'''
Take the docs/ folder and return a list of chunks. Each chunk has the file's title in front of one paragraph, plus the name of the file it came from.
'''

# Path("some/folder") makes a path object that points at a folder
# That object has a .glob("pattern") method, which returns every file in the folder whos name matches a pattern like "*.txt"
# Path has a .name attribute that gives just the filename

def build_chunks():
    from pathlib import Path

    folder = Path("docs") # this is a relative path
    chunks = []
    for file in folder.glob("*.txt"):
        text = file.read_text(encoding="utf-8")
        paragraphs = text.split("\n\n")
        paragraphs = [p.strip() for p in paragraphs] # strip the \n at the end of each paragraph
        title = paragraphs[0]
        body = paragraphs[1:]
        for paragraph in body:
            individual_chunk = {"text": f"{title}\n{paragraph}", "source": file.name}
            chunks.append(individual_chunk)
        
    return chunks

if __name__ == "__main__":
    chunks = build_chunks()
    print(len(chunks))
    print(chunks[0])