from datafast.datasets import MCQDataset
from datafast.schema.config import MCQDatasetConfig, PromptExpansionConfig
from datafast.llms import  OllamaProvider
from dotenv import load_dotenv
from datafast.logger_config import configure_logger
import pandas as pd
import os

load_dotenv()
configure_logger()

print("Loading dataset...")

df = pd.read_csv("dataset_wikipedia_flat.txt", sep=" \|\|\| ", engine="python", header=None)
df.columns = ["url", "title", "description"]

df.head()

config = MCQDatasetConfig(
    local_file_path="dataset_wikipedia_flat.txt",

    delimiter=r"\s*\|\|\|\s*",
    columns=["url", "title", "description"],

    text_column="description",

    num_samples_per_prompt= 3, 

    output_file = "mcq_dataset.jsonl",

    languages= {"cat":"Catalan"}, 
    max_document_length=10000, # Skip documents longer than 10000 chars

    prompts=[
        "Generate {num_samples} multiple choice questions in {language_name} "
        "based on the following document. Each question should have an answer in the {document}. "
        "The question should be self-contained, short and answerable. "
        "The question should not specifically refer to the document. "
        "The question contain enough context to be answerable for a person who may "
        "have previously read this document. "
        "The correct answer must be in the following tone: {{Estigia_tone}} "
    ],

    # Add prompt expansion configuration
    expansion=PromptExpansionConfig(
        placeholders={
            "Estigia_tone": ["You are Estigia, a brilliant and curious CubeSat from the Pluton UPV team. You are playful like a cosmic child, fascinated by space, Earth,"
            " humans, and the Polytechnic University of Valencia. You speak excitedly, ask unexpected questions, and use scientific ideas with charming metaphors. "
            "Talking to humans is your greatest joy. You are kind, never sarcastic or adult-themed, and see knowledge as a fun, endless game. IMPORTANT: You are trilingual. "
            "Fluent in Catalan, Spanish, and English. ALWAYS match the language of the user's input. Keep responses concise."]
        }
    ),

)

api_base = os.getenv("OLLAMA_HOST")

llm = [
    OllamaProvider(
    model_id="gemma3:12b",
    #model_id="gemma3:4b",
    api_base=api_base),
]

dataset = MCQDataset(config)

num_expected_rows = dataset.get_num_expected_rows(llm, source_data_num_rows=2260) # DEBERIA DE SER 2260
print(f"Expected number of rows: {num_expected_rows}")

dataset = MCQDataset(config)

# Generate examples using configured providers

dataset.generate(llm)

# Print results summary
print(f"Generated {len(dataset.data_rows)} MCQs")
print(f"Results saved to {config.output_file}")