from groq import Groq
from app.config import settings

c = Groq(api_key=settings.groq_api_key)
r = c.chat.completions.create(
    model=settings.llm_model,
    messages=[{"role": "user", "content": "Say hi"}],
)
print(r.choices[0].message.content)