
# 🔍 RAG Evaluation Script (with Ragas) 🧪

Hi there! 👋  
This is a lightweight, self-contained script for evaluating your RAG (Retrieval-Augmented Generation) pipeline using the [Ragas](https://github.com/explodinggradients/ragas) library.  
It provides useful **quantitative metrics and visual charts** to help you assess and improve the quality of your RAG system.  

---

## 🚀 What You’ll Need

To run this script, make sure you already have:
- ✅ A **built vector database** (we use Chroma)
- ✅ A **downloaded embedding model** on your local machine (e.g. GTE or BGE)

If you're unfamiliar with how to build these components, check out my full project and tutorials here 👉 [labor_law_RAG ](https://github.com/1Shuangjiang1/labor_law_RAG)
It includes everything from vector DB setup, embedding, document parsing, to full RAG pipeline construction.

---

## 📊 What This Script Does

This project focuses specifically on **evaluating your RAG-generated results** using the [ragas](https://github.com/explodinggradients/ragas) library.  
It computes key evaluation metrics, including:

The script will also generate:

- 📄 `rag_evaluation_detailed_result.csv` – the full evaluation result table
- 📦 `rrag_evaluation_boxplot.png` – boxplot showing metric distribution

If you're curious about the reasoning and design, I've written a full blog post explaining everything step-by-step 👇  [MYBOLG](https://1shuangjiang1.github.io/)

---

## 📁 Project Structure

```
├── rag_eval_pipeline.py       # 🧠 Main script – run this!
├── requirements.txt           # 📦 Dependencies
```
## ⚙️ How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Make sure your **vector DB and embedding model path** are correctly set in the script arguments.

3. Replace the placeholder with your actual **API key** in the environment or directly in the code:


4. Run the main script:

```bash
python rag_eval_pipeline.py 
```

> 📝 You can overwrite the default questions or reference answers in the code if you'd like to evaluate your own examples!

---


Hope this helps! If it does, give a ⭐ and feel free to reach out with issues or questions!
