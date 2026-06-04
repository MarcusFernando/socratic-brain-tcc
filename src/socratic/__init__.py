"""
Exports públicos do módulo do Assistente Socrático
"""

from src.socratic.brain import SocraticBrain
from src.socratic.prompts import SOCRATIC_SYSTEM_PROMPT, SOCRATIC_USER_TEMPLATE

__all__ = [
    "SocraticBrain",
    "SOCRATIC_SYSTEM_PROMPT",
    "SOCRATIC_USER_TEMPLATE",
]
