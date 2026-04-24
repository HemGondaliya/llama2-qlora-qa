"""
src/langchain_pipeline.py
-------------------------
Wraps the fine-tuned (or base) model as a LangChain LLM and builds a
reusable Q&A chain.

Usage:
    from src.model_loader import load_finetuned_model
    from src.langchain_pipeline import build_qa_chain

    model, tokenizer = load_finetuned_model("meta-llama/Llama-2-7b-hf",
                                            "./outputs/llama2-qlora-qa")
    qa = build_qa_chain(model, tokenizer)
    answer = qa.invoke({"context": "...", "question": "..."})
"""
from __future__ import annotations

from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable


QA_TEMPLATE = (
    "Below is an instruction that describes a task, paired with an input "
    "that provides further context. Write a response that appropriately "
    "completes the request.\n\n"
    "### Instruction:\nAnswer the question based only on the given context. "
    "If the answer is not in the context, say you don't know.\n\n"
    "### Input:\nContext: {context}\n\nQuestion: {question}\n\n"
    "### Response:\n"
)


def build_qa_chain(
    model,
    tokenizer,
    max_new_tokens: int = 256,
    temperature: float = 0.1,
    top_p: float = 0.9,
) -> Runnable:
    """
    Build a LangChain runnable: prompt | LLM | string parser.

    The HuggingFace pipeline is instantiated with `return_full_text=False`
    so the chain output contains only the model's answer (not the prompt
    echoed back).
    """
    hf_pipe = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=temperature > 0,
        top_p=top_p,
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    llm = HuggingFacePipeline(pipeline=hf_pipe)

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=QA_TEMPLATE,
    )
    # LCEL composition: prompt → LLM → string output.
    chain = prompt | llm | StrOutputParser()
    return chain


def answer_question(chain: Runnable, context: str, question: str) -> str:
    """Convenience wrapper: single Q&A call against the chain."""
    return chain.invoke({"context": context, "question": question}).strip()
