"""All prompts used in the project, shared by captioning and training."""

# The prompts we compare (P = Arabic, Approach B; E = English, Approach A). Choose one by name with --prompt.
PROMPTS = {
    "P1": "اكتب جملة واحدة قصيرة باللغة العربية الفصحى تصف هذه الصورة.",
    "P2": "اكتب جملة واحدة قصيرة (أقل من 12 كلمة) باللغة العربية الفصحى تصف الصورة: من أو ما الموجود فيها، وماذا يفعل، وأين. اذكر الألوان إن كانت واضحة. لا تذكر أي شيء غير موجود في الصورة. اكتب الجملة فقط.",
}
# P3 = P2 plus one example of the style we want, on a new line
PROMPTS["P3"] = PROMPTS["P2"] + "\nمثال على الأسلوب المطلوب: رجل يرتدي قميصا أحمر يركب دراجة في الشارع."
# P4 = P3 plus one clearer "Arabic only" sentence, because P1-P3 sometimes switch to Chinese or English
PROMPTS["P4"] = PROMPTS["P3"] + "\nاستخدم كلمات عربية فقط، ولا تكتب أي كلمة بلغة أخرى."

# English prompts for Approach A (caption in English, then translate).
PROMPTS["E1"] = "Write one short sentence in English describing this image."   # basic, like P1
# E2 = the English version of P4, so Approaches A and B get equal instructions
PROMPTS["E2"] = (
    "Write one short sentence (fewer than 12 words) in English describing the image: who or what is in it, "
    "what they are doing, and where. Mention colors if they are clear. Do not mention anything that is not "
    "in the image. Write only the sentence."
    "\nExample of the required style: A man in a red shirt is riding a bicycle in the street."
    "\nUse English words only.")
# E3 = E2 with a shorter word limit, to test whether length causes Approach A's lower scores
PROMPTS["E3"] = PROMPTS["E2"].replace("fewer than 12 words", "fewer than 8 words")
