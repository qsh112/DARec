"""Load BERT tokenizer/model from local preprocess/models when available."""
from model_paths import BERT_DIR


def load_bert():
    from transformers import BertModel, BertTokenizer

    if (BERT_DIR / "config.json").exists():
        tokenizer = BertTokenizer.from_pretrained(str(BERT_DIR), local_files_only=True)
        model = BertModel.from_pretrained(str(BERT_DIR), local_files_only=True)
    else:
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        model = BertModel.from_pretrained("bert-base-uncased")
    model.eval()
    return tokenizer, model
