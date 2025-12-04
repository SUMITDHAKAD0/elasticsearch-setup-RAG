import os
import time


# from sentence_transformers import CrossEncoder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"Using device: {device}")
# if device == "cuda":
#     print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
#     print(f"CUDA Memory Available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")



class Model:
    def __init__(self) -> None:
        print("Initializing Model class")
        self.start_time = time.time()

    def log_model_loading_time(self, model_name):
        end_time = time.time()
        loading_time = end_time - self.start_time
        print(f"{model_name} loading time: {loading_time:.2f} seconds")
        self.start_time = time.time()  # Reset timer for next operation

    
    def get_llm_model(self):
        try:
            model_name = os.getenv("QWEN_MODEL_NAME")
            llm = ChatOpenAI(
                openai_api_base = os.getenv("QWEN_API_URL"), 
                api_key = os.getenv("API_KEY"),
                model = model_name,
                stream_usage = True,
                temperature = None,
                max_tokens = 1024,
                timeout = None,
                reasoning_effort = "low",
                max_retries = 2,
            )
            print(f'Loaded {model_name} model')
            self.log_model_loading_time(f"{model_name}")
            return llm
        except Exception as e:
            print(f'Error loading {model_name}: {str(e)}')
            raise

    def get_embedding_model(self):
        try:
            model_name = os.getenv("NOMIC_MODEL_NAME")
            embedding = OpenAIEmbeddings(
                model = model_name,
                openai_api_base = os.getenv("NOMIC_API_URL"), 
                api_key = os.getenv("API_KEY")
            )

            print(f'Loaded {model_name} embedding')
            self.log_model_loading_time(f"{model_name}")
            return embedding
            
        except Exception as e:
            print(f'Error loading {model_name}: {str(e)}')
            raise


    
    def __del__(self):
        total_time = time.time() - self.start_time
        print(f"Total model initialization time: {total_time:.2f} seconds")


    