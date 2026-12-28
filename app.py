from modules.pdf_processor import extract_text_from_pdf
from modules.text_chunker import split_text_into_chunks
from modules.embeddings import generate_embeddings
from pypdf import PdfReader

#PDF Path
path = "data/DAA U1.pdf"

extracted_text = extract_text_from_pdf(path)

#print("Extracted Text:",extracted_text)

#Get PDF Information
reader = PdfReader(path)

#Extracted Text and Key Details about the pdf
print("PDF Processing Successful!")
print("Total Pages:",len(reader.pages))
print("Total Characters:",len(extracted_text))

print("\n Extracted Text")
print(extracted_text[:10])

#Chunks:Dividing the Text into Smaller Sections
chunks = split_text_into_chunks(extracted_text)

embeddings = generate_embeddings(chunks)

print("Number of Chunks:",len(chunks))

print("Embeddings Shape:",embeddings.shape)

print("First Embedding:",embeddings[0])
for i, chunk in enumerate(chunks[:2]):
    print(f"\nChunk{i+1}")
    print(chunk)

