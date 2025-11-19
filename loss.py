from typing import Any
from pydantic import BaseModel
import torch
import torch.nn as nn
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()


class LLMResult(BaseModel):
    loss: float
    grad: list[list[float]]


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash").with_structured_output(LLMResult)


def llm_compute_loss_and_grad(pred_list, target_list, context=None):
    # Optional context block in the prompt
    context_block = (
        f"\nContext (description of the problem):\n{context}\n" if context else ""
    )

    prompt = f"""
Given this prediction tensor:
{pred_list}

and this target tensor:
{target_list}

{context_block}

You are acting as a custom loss function specifically designed for this problem.
You are the best loss function ever created for this task.
Return structured output:

- loss: a float
- grad: a list that has the exact same shape as pred_list (dLoss/dPred)

Return only valid structured output (no explanation).
"""

    result: LLMResult = llm.invoke(prompt)
    return result.loss, result.grad


class LLMLossFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, pred, target, context):
        pred_list = pred.detach().cpu().tolist()
        target_list = target.detach().cpu().tolist()

        loss_value, grad_list = llm_compute_loss_and_grad(
            pred_list,
            target_list,
            context=context,
        )

        ctx.grad_list = grad_list
        ctx.pred_shape = pred.shape

        return torch.tensor(loss_value, dtype=torch.float32, device=pred.device)

    @staticmethod
    def backward(ctx, grad_output):
        grad_pred = torch.tensor(
            ctx.grad_list, dtype=torch.float32, device=grad_output.device
        )
        grad_pred = grad_pred.reshape(ctx.pred_shape)

        return grad_pred * grad_output, None, None  # last None = context has no grad


class LLMLoss(nn.Module):
    def __init__(self, context=None):
        """
        context: Optional string describing the problem.
        The LLM will get this as guidance for producing loss/gradients.
        """
        super().__init__()
        self.context = context

    def forward(self, pred, target):
        return LLMLossFunction.apply(pred, target, self.context)
