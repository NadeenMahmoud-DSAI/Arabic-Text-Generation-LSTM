import wikipedia
import time
import re

def clean_arabic_text(text):
    tashkeel = re.compile(r'[\u064B-\u065F\u0670]')
    text = re.sub(tashkeel, '', text)
    text = re.sub(r'[^\u0621-\u064A\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

wikipedia.set_lang("ar")

titles = [
    "ثقب أسود", "ثقب دودي", "أفق الحدث", "زمكان", "مادة مظلمة", 
    "طاقة مظلمة", "الانفجار العظيم", "تلسكوب جيمس ويب الفضائي", 
    "كوكب خارج المجموعة الشمسية", "نطاق صالح للسكن", "حياة خارج الأرض", 
    "موجة جاذبية", "مفارقة فيرمي", "مستعر أعظم", "سديم الجبار", 
    "تمدد الكون", "إشعاع الخلفية الكونية الميكروي", "كبلر-186اف", 
    "نسبية عامة", "مصير الكون"
]

filename = "astronomy_data.txt"
print(f"Scraping {len(titles)} articles to build {filename}...\n")

with open(filename, "w", encoding="utf-8") as file:
    for topic in titles:
        try:
            page = wikipedia.page(topic)
            
            # 2. Pass the raw content through your cleaner
            cleaned_content = clean_arabic_text(page.content)
            
            # 3. Write the clean text to your file, separated by a space
            file.write(cleaned_content + " ") 
            
            print(f"Added and cleaned: {topic}")
            time.sleep(0.5)
            
        except wikipedia.exceptions.DisambiguationError as e:
            print(f"Disambiguation for '{topic}' - skipped.")
        except Exception as e:
            print(f"Error with '{topic}': {e}")

print(f"\nDataset ready! Check the size of {filename}.")