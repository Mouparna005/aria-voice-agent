"""
Technology and region awareness for project / case-study questions.

1. A question that names a technology ("Which Java projects has Beas done?", "জাভা প্রজেক্ট", "जावा प्रोजेक्ट")
   is answered with the case studies that used it, and the suggestions after the answer are other case
   studies built with that technology.
2. A question that names a country or region ("projects in Africa", "আমেরিকার কেস স্টাডি") is answered with
   the case studies from there, and the suggestions are other case studies from there. When both are named,
   both must hold.

The case-study facts come from the dataset columns tech_tags, country, region, case_title, case_title_bn
and case_title_hi (filled from www.beasconsultancy.com). Nothing here invents a project: every title and
link is read from the dataset.
"""
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional

TOPIC_ROUTER_ENABLED = os.getenv("AGENT_TOPIC_ROUTER", "on").strip().lower() not in ("0", "off", "false", "no")
MAX_LISTED = int(os.getenv("AGENT_TOPIC_MAX_LISTED", "3"))         # projects named in the answer
MAX_SUGGESTIONS = int(os.getenv("AGENT_TOPIC_MAX_SUGGESTIONS", "3"))  # case studies offered after it

_BN = "ঀ-৿"
_HI = "ऀ-ॿ"


def _w(words: str) -> str:
    """Latin words with word boundaries; '|' separated."""
    return r"(?<![a-z0-9])(?:" + words + r")(?![a-z0-9])"


def _bn(words: str) -> str:
    """Bengali words; any inflection may follow (জাভা, জাভার, জাভাতে)."""
    return r"(?<![" + _BN + r"])(?:" + words + r")"


def _hi(words: str) -> str:
    return r"(?<![" + _HI + r"])(?:" + words + r")"


# canonical id: (English label, Bengali label, Hindi label, [patterns])
TECHS: Dict[str, tuple] = {
    "springboot": ("Spring Boot", "স্প্রিং বুট", "स्प्रिंग बूट",
                   [_w(r"spring\s*-?\s*boot|springboot"), _bn(r"স্প্রিং\s*বুট"), _hi(r"स्प्रिंग\s*ब[ूु]ट")]),
    "spring": ("Spring", "স্প্রিং", "स्प्रिंग",
               [_w(r"spring\s+framework|spring\s+mvc|spring"), _bn(r"স্প্রিং"), _hi(r"स्प्रिंग")]),
    "java": ("Java", "জাভা", "जावा",
             [_w(r"java|j2ee|jee"), _bn(r"জাভা|জাভ়া|যাভা"), _hi(r"जावा|जाव़ा"),
              _bn(r"যাওয়া(?=\s*(?:রিলেটেড|সম্পর্কিত|প্রজেক্ট|প্রোজেক্ট|ডেভেলপার|টেকনোলজি|প্রযুক্তি|দিয়ে|দিয়ে))")]),
    "dotnet": (".NET", "ডট নেট", "डॉट नेट",
               [_w(r"dotnet|dot\s*net|asp\s*\.?\s*net|csharp|c\s*sharp|c#|vb\.?net"), r"(?<![a-z0-9])\.net(?![a-z0-9])",
                _bn(r"ডট\s*নেট|ডটনেট|সি\s*শার্প|সিশার্প"), _hi(r"डॉट\s*नेट|डॉटनेट|डोट\s*नेट|सी\s*शार्प")]),
    "python": ("Python", "পাইথন", "पायथन", [_w(r"python"), _bn(r"পাইথন|পাইথান"), _hi(r"पायथन|पाइथन")]),
    "django": ("Django", "জ্যাঙ্গো", "जैंगो", [_w(r"django"), _bn(r"জ্যাঙ্গো|জ্যাংগো"), _hi(r"जैंगो|डीजैंगो")]),
    "fastapi": ("FastAPI", "ফাস্টএপিআই", "फ़ास्टएपीआई", [_w(r"fast\s*api"), _bn(r"ফাস্ট\s*এপিআই"), _hi(r"फ़?ास्ट\s*एपीआई")]),
    "php": ("PHP", "পিএইচপি", "पीएचपी", [_w(r"php"), _bn(r"পিএইচপি|পি\s*এইচ\s*পি"), _hi(r"पीएचपी|पी\s*एच\s*पी")]),
    "codeigniter": ("CodeIgniter", "কোডইগনাইটার", "कोडइग्नाइटर",
                    [_w(r"code\s*igniter"), _bn(r"কোড\s*ইগনাইটার"), _hi(r"कोड\s*इग्नाइटर")]),
    "laravel": ("Laravel", "লারাভেল", "लारावेल", [_w(r"laravel"), _bn(r"লারাভেল"), _hi(r"लारावेल")]),
    "wordpress": ("WordPress", "ওয়ার্ডপ্রেস", "वर्डप्रेस", [_w(r"word\s*press"), _bn(r"ওয়ার্ড\s*প্রেস|ওয়ার্ড\s*প্রেস"), _hi(r"वर्ड\s*प्रेस")]),
    "magento": ("Magento", "ম্যাজেন্টো", "मैजेंटो", [_w(r"magento|majento"), _bn(r"ম্যাজেন্টো"), _hi(r"मैजेंटो|मजेंटो")]),
    "react_native": ("React Native", "রিঅ্যাক্ট নেটিভ", "रिएक्ट नेटिव",
                     [_w(r"react\s*native"), _bn(r"রি\s*অ্যাক্ট\s*নেটিভ|রিয়্যাক্ট\s*নেটিভ|রিএক্ট\s*নেটিভ"), _hi(r"रि\s*एक्ट\s*नेटिव")]),
    "react": ("React", "রিঅ্যাক্ট", "रिएक्ट",
              [_w(r"react\s*js|reactjs|react"), _bn(r"রি\s*অ্যাক্ট|রিয়্যাক্ট|রিএক্ট"), _hi(r"रि\s*एक्ट|रिऐक्ट")]),
    "angular": ("Angular", "অ্যাঙ্গুলার", "एंगुलर", [_w(r"angular\s*js|angularjs|angular"), _bn(r"অ্যাঙ্গুলার|এঙ্গুলার|অ্যাংগুলার"), _hi(r"एंगुलर|ऐंगुलर|एंग्युलर")]),
    "nodejs": ("Node.js", "নোড জেএস", "नोड जेएस", [_w(r"node\s*\.?\s*js|nodejs|node"), _bn(r"নোড\s*জে\s*এস|নোডজেএস"), _hi(r"नोड\s*जे\s*एस|नोडजेएस")]),
    "ionic": ("Ionic", "আয়োনিক", "आयोनिक", [_w(r"ionic"), _bn(r"আয়োনিক|আয়োনিক|আইওনিক"), _hi(r"आयोनिक|आयनिक")]),
    "android": ("Android", "অ্যান্ড্রয়েড", "एंड्रॉइड", [_w(r"android"), _bn(r"অ্যান্ড্রয়েড|অ্যান্ড্রয়েড|এন্ড্রয়েড|এন্ড্রয়েড"), _hi(r"एंड्रॉइड|एंड्रॉयड|एंड्रायड")]),
    "ios": ("iOS", "আইওএস", "आईओएस", [_w(r"ios|iphone"), _bn(r"আইওএস|আই\s*ও\s*এস|আইফোন"), _hi(r"आईओएस|आई\s*ओ\s*एस|आईफ़?ोन")]),
    "kotlin": ("Kotlin", "কোটলিন", "कोटलिन", [_w(r"kotlin"), _bn(r"কোটলিন|কটলিন"), _hi(r"कोटलिन")]),
    "swift": ("Swift", "সুইফট", "स्विफ़्ट", [_w(r"swift"), _bn(r"সুইফট|সুইফ্ট"), _hi(r"स्विफ़?्ट")]),
    "phonegap": ("PhoneGap", "ফোনগ্যাপ", "फ़ोनगैप", [_w(r"phone\s*gap|cordova"), _bn(r"ফোন\s*গ্যাপ"), _hi(r"फ़?ोन\s*गैप")]),
    "aws": ("AWS", "এডব্লিউএস", "एडब्ल्यूएस",
            [_w(r"aws|amazon\s+web\s+services?|amazon\s+cloud|aws\s+lambda|lambda"),
             _bn(r"এডব্লিউএস|এ\s*ডব্লিউ\s*এস|অ্যামাজন\s*ওয়েব|অ্যামাজন\s*ওয়েব|অ্যামাজন\s*ক্লাউড"),
             _hi(r"एडब्ल्यूएस|ए\s*डब्ल्यू\s*एस|अमेज़?न\s*वेब|अमेज़?न\s*क्लाउड")]),
    "azure": ("Azure", "অ্যাজুর", "एज़्योर", [_w(r"azure|microsoft\s+cloud"), _bn(r"অ্যাজুর|অ্যাজিওর|আজুর|এজিউর"), _hi(r"एज़्?योर|अज़ूर|एज़्?यूर")]),
    "oracle": ("Oracle", "ওরাকল", "ओरेकल", [_w(r"oracle"), _bn(r"ওরাকল|ওরাক্যাল"), _hi(r"ओरेकल|ओरैकल|ऑरेकल")]),
    "kubernetes": ("Kubernetes", "কুবারনেটিস", "कुबरनेटीस", [_w(r"kubernetes|kubernetics|k8s"), _bn(r"কুবার\s*নেটিস|কুবারনেটস"), _hi(r"कुबर\s*नेटी?स|कुबेरनेटीस")]),
    "quarkus": ("Quarkus", "কোয়ারকাস", "क्वार्कस", [_w(r"quarkus"), _bn(r"কোয়ার্কাস|কোয়ারকাস|কোয়ারকাস"), _hi(r"क्वार्कस")]),
    "kafka": ("Kafka", "কাফকা", "काफ़्का", [_w(r"kafka"), _bn(r"কাফকা"), _hi(r"काफ़?्का")]),
    "mysql": ("MySQL", "মাইএসকিউএল", "माईएसक्यूएल", [_w(r"my\s*sql|mariadb|maria\s*db"), _bn(r"মাই\s*এসকিউএল|মাই\s*সিকুয়েল"), _hi(r"माई\s*एसक्यूएल|माय\s*एसक्यूएल")]),
    "sqlserver": ("SQL Server", "এসকিউএল সার্ভার", "एसक्यूएल सर्वर",
                  [_w(r"ms\s*-?\s*sql|mssql|sql\s*server|microsoft\s+sql"), _bn(r"এসকিউএল\s*সার্ভার|এমএস\s*এসকিউএল"), _hi(r"एसक्यूएल\s*सर्वर|एमएस\s*एसक्यूएल")]),
    "postgres": ("PostgreSQL", "পোস্টগ্রেস", "पोस्टग्रेस", [_w(r"postgres(?:ql)?|postgre\s*sql"), _bn(r"পোস্টগ্রে"), _hi(r"पोस्टग्रे")]),
    "mongodb": ("MongoDB", "মংগোডিবি", "मोंगोडीबी", [_w(r"mongo\s*db|mongo"), _bn(r"মংগো|মঙ্গো"), _hi(r"मोंगो|मॉन्गो")]),
    "sqlite": ("SQLite", "এসকিউলাইট", "एसक्यूलाइट", [_w(r"sqlite|sql\s*lite"), _bn(r"এসকিউ\s*লাইট"), _hi(r"एसक्यू\s*लाइट")]),
    "dynamodb": ("DynamoDB", "ডায়নামোডিবি", "डायनेमोडीबी", [_w(r"dynamo\s*db|dynamo"), _bn(r"ডায়নামো|ডায়নামো"), _hi(r"डायनेमो|डायनामो")]),
    "iot": ("IoT", "আইওটি", "आईओटी", [_w(r"iot|internet\s+of\s+things|rfid"), _bn(r"আইওটি|আই\s*ও\s*টি|আরএফআইডি"), _hi(r"आईओटी|आई\s*ओ\s*टी|आरएफ़?आईडी")]),
    "computer_vision": ("computer vision", "কম্পিউটার ভিশন", "कंप्यूटर विज़न",
                        [_w(r"computer\s+vision|vision\s*ai|yolo(?:v\d+)?|object\s+detection|cctv\s+analytics"),
                         _bn(r"কম্পিউটার\s*ভিশন|ভিশন\s*এআই|ইয়োলো"), _hi(r"कंप्यूटर\s*विज़?न|विज़?न\s*एआई|योलो")]),
    "ai": ("AI", "এআই", "एआई",
           [_w(r"ai|artificial\s+intelligence|machine\s+learning|ml|llm|llms|genai|nlp|deep\s+learning"),
            _bn(r"এআই|এ\s*আই|আর্টিফিশিয়াল\s*ইন্টেলিজেন্স|মেশিন\s*লার্নিং|কৃত্রিম\s*বুদ্ধিমত্তা"),
            _hi(r"एआई|ए\s*आई|आर्टिफ़िशियल\s*इंटेलिजेंस|मशीन\s*लर्निंग|कृत्रिम\s*बुद्धिमत्ता")]),
    "powerbi": ("Power BI", "পাওয়ার বিআই", "पावर बीआई", [_w(r"power\s*bi"), _bn(r"পাওয়ার\s*বি\s*আই|পাওয়ার\s*বি\s*আই"), _hi(r"पावर\s*बी\s*आई")]),
    "r": ("R Shiny", "আর শাইনি", "आर शाइनी", [_w(r"r\s*shiny|shiny|r\s+language|r\s+programming"), _bn(r"আর\s*শাইনি|শাইনি"), _hi(r"आर\s*शाइनी|शाइनी")]),
    "alfresco": ("Alfresco", "অ্যালফ্রেস্কো", "अल्फ़्रेस्को", [_w(r"alfresco|liferay"), _bn(r"অ্যালফ্রেস্কো|লাইফরে"), _hi(r"अल्फ़?्रेस्को|लाइफ़?रे")]),
    "sharepoint": ("SharePoint", "শেয়ারপয়েন্ট", "शेयरपॉइंट", [_w(r"share\s*point"), _bn(r"শেয়ার\s*পয়েন্ট|শেয়ার\s*পয়েন্ট"), _hi(r"शेयर\s*पॉइंट")]),
    "streaming": ("streaming", "স্ট্রিমিং", "स्ट्रीमिंग", [_w(r"streaming|wowza|webrtc|live\s*stream"), _bn(r"স্ট্রিমিং|ওয়াওজা"), _hi(r"स्ट्रीमिंग")]),
    "cloud": ("cloud", "ক্লাউড", "क्लाउड", [_w(r"cloud"), _bn(r"ক্লাউড"), _hi(r"क्लाउड")]),
    "mobile": ("mobile app", "মোবাইল অ্যাপ", "मोबाइल ऐप",
               [_w(r"mobile\s+apps?|mobile\s+application|app\s+development"), _bn(r"মোবাইল\s*অ্যাপ|মোবাইল\s*অ্যাপ"), _hi(r"मोबाइल\s*(?:ऐप|एप)")]),
    "accessibility": ("website accessibility", "ওয়েবসাইট অ্যাক্সেসিবিলিটি", "वेबसाइट एक्सेसिबिलिटी",
                      [_w(r"accessibility|wcag|gigw|ux4g"), _bn(r"অ্যাক্সেসিবিলিটি"), _hi(r"एक्सेसिबिलिटी")]),
}

# A tech that is part of a more specific one already found is not counted twice ("spring boot" is not "spring").
# Broad words: alone, on an unmatched question, they are not enough to replace the normal search
_BROAD = {"mobile", "cloud", "ai", "streaming"}

_TITLE_STOP = set("""app apps application applications system systems project projects portal the and for with from in on of to
management services service solution solutions platform website web online case study mobile new
অ্যাপ অ্যাপ্লিকেশন সিস্টেম প্রজেক্ট পোর্টাল ও এবং জন্য দিয়ে মোবাইল সার্ভিস ম্যানেজমেন্ট ওয়েবসাইট প্ল্যাটফর্ম অনলাইন
ऐप एप्लिकेशन सिस्टम प्रोजेक्ट पोर्टल और का की के से लिए मोबाइल सर्विस मैनेजमेंट वेबसाइट प्लेटफ़ॉर्म ऑनलाइन""".split())

_SHADOWS = {"springboot": {"spring"}, "react_native": {"react"}, "computer_vision": {"ai"}}

# country: (en, bn locative, bn genitive, hi locative, hi genitive, region, [patterns])
COUNTRIES: Dict[str, tuple] = {
    "India": ("India", "ভারতে", "ভারতের", "भारत में", "भारत का", "Asia",
              [_w(r"india|indian|domestic"), _bn(r"ভারত|ইন্ডিয়া|ইন্ডিয়া|দেশের\s*ভিতরে"), _hi(r"भारत|इंडिया|हिंदुस्तान")]),
    "USA": ("the USA", "আমেরিকায়", "আমেরিকার", "अमेरिका में", "अमेरिका का", "North America",
            [_w(r"usa|u\.s\.a\.?|u\.s\.|united\s+states|america|american|new\s+york"),
             _bn(r"আমেরিকা|ইউএসএ|ইউ\s*এস\s*এ|মার্কিন|যুক্তরাষ্ট্র|নিউ\s*ইয়র্ক"), _hi(r"अमेरिका|अमरीका|यूएसए|यू\s*एस\s*ए|न्यूयॉर्क")]),
    "Netherlands": ("the Netherlands", "নেদারল্যান্ডসে", "নেদারল্যান্ডসের", "नीदरलैंड में", "नीदरलैंड का", "Europe",
                    [_w(r"netherlands|holland"), _bn(r"নেদারল্যান্ড|হল্যান্ড"), _hi(r"नीदरलैंड|हॉलैंड")]),
    "Saudi Arabia": ("Saudi Arabia", "সৌদি আরবে", "সৌদি আরবের", "सऊदी अरब में", "सऊदी अरब का", "Middle East",
                     [_w(r"saudi|ksa"), _bn(r"সৌদি"), _hi(r"सऊदी|साउदी")]),
    "Malawi": ("Malawi", "মালাউইতে", "মালাউইয়ের", "मलावी में", "मलावी का", "Africa",
               [_w(r"malawi"), _bn(r"মালাউই|মালাবি"), _hi(r"मलावी")]),
    "Nigeria": ("Nigeria", "নাইজেরিয়ায়", "নাইজেরিয়ার", "नाइजीरिया में", "नाइजीरिया का", "Africa",
                [_w(r"nigeria|nigerian"), _bn(r"নাইজেরিয়া|নাইজেরিয়া"), _hi(r"नाइजीरिया")]),
    "Bhutan": ("Bhutan", "ভুটানে", "ভুটানের", "भूटान में", "भूटान का", "Asia",
               [_w(r"bhutan"), _bn(r"ভুটান"), _hi(r"भूटान")]),
    "Hong Kong": ("Hong Kong", "হংকংয়ে", "হংকংয়ের", "हांगकांग में", "हांगकांग का", "Asia",
                  [_w(r"hong\s*kong"), _bn(r"হং\s*কং"), _hi(r"हांग\s*कांग|हॉन्ग\s*कॉन्ग")]),
    "Australia": ("Australia", "অস্ট্রেলিয়ায়", "অস্ট্রেলিয়ার", "ऑस्ट्रेलिया में", "ऑस्ट्रेलिया का", "Australia",
                  [_w(r"australia|australian"), _bn(r"অস্ট্রেলিয়া|অস্ট্রেলিয়া"), _hi(r"ऑस्ट्रेलिया|आस्ट्रेलिया")]),
}

# region: (en, bn loc, bn gen, hi loc, hi gen, [patterns]) ; "abroad" means every country but India
REGIONS: Dict[str, tuple] = {
    "Africa": ("Africa", "আফ্রিকায়", "আফ্রিকার", "अफ़्रीका में", "अफ़्रीका का", [_w(r"africa|african"), _bn(r"আফ্রিকা"), _hi(r"अफ़?्रीका")]),
    "Europe": ("Europe", "ইউরোপে", "ইউরোপের", "यूरोप में", "यूरोप का", [_w(r"europe|european"), _bn(r"ইউরোপ"), _hi(r"यूरोप")]),
    "Middle East": ("the Middle East", "মধ্যপ্রাচ্যে", "মধ্যপ্রাচ্যের", "मध्य पूर्व में", "मध्य पूर्व का",
                    [_w(r"middle\s+east|gulf|arab"), _bn(r"মধ্যপ্রাচ্য|মিডল\s*ইস্ট|উপসাগরীয়|উপসাগরীয়"), _hi(r"मध्य\s*पूर्व|मिडल\s*ईस्ट|खाड़ी|खाडी")]),
    "North America": ("North America", "উত্তর আমেরিকায়", "উত্তর আমেরিকার", "उत्तरी अमेरिका में", "उत्तरी अमेरिका का",
                      [_w(r"north\s+america")]),
    "Asia": ("Asia", "এশিয়ায়", "এশিয়ার", "एशिया में", "एशिया का", [_w(r"asia|asian"), _bn(r"এশিয়া|এশিয়া"), _hi(r"एशिया")]),
    "abroad": ("other countries", "বিদেশে", "বিদেশের", "विदेश में", "विदेश का",
               [_w(r"abroad|overseas|foreign|international|outside\s+india|other\s+countries"),
                _bn(r"বিদেশ|বিদেশি|বিদেশী|আন্তর্জাতিক|ভারতের\s*বাইরে|অন্য\s*দেশ"),
                _hi(r"विदेश|विदेशी|अंतरराष्ट्रीय|अंतर्राष्ट्रीय|भारत\s*के\s*बाहर|दूसरे\s*देश")]),
}

# The question is about projects / case studies / clients / work done
_INTENT = re.compile("|".join([
    _w(r"projects?|case\s*stud(?:y|ies)|casestud(?:y|ies)|clients?|customers?|portfolio|work(?:ed|s)?|done|built|build|"
       r"developed|delivered|experience|implemented|solutions?|apps?|applications?|examples?|used|using"),
    _bn(r"প্রজেক্ট|প্রোজেক্ট|প্রকল্প|কেস\s*স্টাডি|কেস্টাডি|কেসস্টাডি|ক্লায়েন্ট|ক্লায়েন্ট|গ্রাহক|কাজ|করেছে|করেছেন|"
        r"বানিয়েছে|বানিয়েছে|তৈরি|অভিজ্ঞতা|অ্যাপ|সলিউশন|সমাধান|ব্যবহার"),
    _hi(r"प्रोजेक्ट|परियोजना|केस\s*स्टडी|केस\s*स्टोरी|क्लाइंट|ग्राहक|काम|किया|किए|किये|बनाया|बनाए|अनुभव|ऐप|सॉल्यूशन|समाधान|उपयोग|इस्तेमाल"),
]))


# Strong intent: the question asks for projects / case studies / clients themselves
_STRONG = re.compile("|".join([
    _w(r"projects?|case\s*stud(?:y|ies)|casestud(?:y|ies)|clients?|customers?|portfolio|examples?"),
    _bn(r"প্রজেক্ট|প্রোজেক্ট|প্রকল্প|কেস\s*স্টাডি|কেস্টাডি|কেসস্টাডি|ক্লায়েন্ট|ক্লায়েন্ট|গ্রাহক"),
    _hi(r"प्रोजेक्ट|परियोजना|केस\s*स्टडी|केस\s*स्टोरी|क्लाइंट|ग्राहक"),
]))


def _clean(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").lower()
    t = t.replace("‌", "").replace("‍", "")
    return re.sub(r"\s+", " ", t)


def detect(text: str) -> Dict[str, Any]:
    """Finds technologies, countries and regions named in a question."""
    t = _clean(text)
    try:
        from .retriever import normalize_text
        t = t + " || " + _clean(normalize_text(text))
    except Exception:
        pass
    techs = [k for k, v in TECHS.items() if any(re.search(p, t) for p in v[3])]
    for k, hidden in _SHADOWS.items():
        if k in techs:
            techs = [x for x in techs if x not in hidden]
    countries = [k for k, v in COUNTRIES.items() if any(re.search(p, t) for p in v[6])]
    regions = [k for k, v in REGIONS.items() if any(re.search(p, t) for p in v[5])]
    if "abroad" in regions and "India" in countries:
        countries.remove("India")                 # "ভারতের বাইরে" = outside India
    if "North America" in regions and "USA" in countries:
        regions.remove("North America")
    return {"techs": techs, "countries": countries, "regions": regions,
            "intent": bool(_INTENT.search(t)), "strong": bool(_STRONG.search(t))}


def _bucket(lang: str) -> str:
    return "bn" if (lang or "").startswith("bn") else ("hi" if (lang or "").startswith("hi") else "en")


def _join(items: List[str], lang: str) -> str:
    conj = {"en": " and ", "bn": " ও ", "hi": " और "}[_bucket(lang)]
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + conj + items[-1]


_BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def _num(n: int, lang: str) -> str:
    return str(n).translate(_BN_DIGITS) if _bucket(lang) == "bn" else str(n)


class TopicRouter:
    def __init__(self, records: List[Dict[str, str]]):
        self.cases: List[Dict[str, Any]] = []
        seen = set()
        for r in records or []:
            tags = [x.strip() for x in (r.get("tech_tags") or "").replace(",", ";").split(";") if x.strip()]
            link = (r.get("link") or "").strip()
            m = re.match(r"^/?casestudy/([^/?#\s]+)", link)
            if not m or not (tags or r.get("country")):
                continue
            slug = m.group(1)
            if slug in seen:
                continue
            seen.add(slug)
            self.cases.append({
                "slug": slug, "link": "/casestudy/" + slug, "tags": set(tags), "tag_list": tags,
                "country": (r.get("country") or "").strip(), "region": (r.get("region") or "").strip(),
                "titles": {"en": (r.get("case_title") or slug.replace("-", " ")).strip(),
                           "bn": (r.get("case_title_bn") or r.get("case_title") or "").strip(),
                           "hi": (r.get("case_title_hi") or r.get("case_title") or "").strip()},
                "record": r,
            })
        self.by_slug = {c["slug"]: c for c in self.cases}
        # words that name one case study only ("teacher", "insurance", "লুভো"): a question naming one is about it
        place_words = set()
        for v in COUNTRIES.values():
            for x in v[:5]:
                place_words |= set(_clean(x).split())
        seen_tok: Dict[str, set] = {}
        for c in self.cases:
            toks = set()
            for t in c["titles"].values():
                toks |= {w.strip(".,") for w in _clean(t).split()}
            c["title_tokens"] = {w for w in toks if len(w) >= 3 and w not in _TITLE_STOP and w not in place_words
                                 and not any(re.search(p, w) for v in TECHS.values() for p in v[3])}
            for w in c["title_tokens"]:
                seen_tok.setdefault(w, set()).add(c["slug"])
        for c in self.cases:
            c["unique_tokens"] = {w for w in c["title_tokens"] if len(seen_tok[w]) == 1}

    @property
    def ready(self) -> bool:
        return TOPIC_ROUTER_ENABLED and bool(self.cases)

    @staticmethod
    def slug_of(record: Optional[Dict[str, str]]) -> str:
        if not record:
            return ""
        m = re.match(r"^/?casestudy/([^/?#\s]+)", (record.get("link") or "").strip())
        return m.group(1) if m else ""

    # ------------------------------------------------------------------ selection
    def _place(self, topic: Dict[str, Any]):
        """The countries a question asks about, and how to say the place."""
        if topic["countries"]:
            names = topic["countries"]
            info = [COUNTRIES[c] for c in names]
            say = {"en": _join([i[0] for i in info], "en"), "bn_loc": _join([i[1] for i in info], "bn"),
                   "bn_gen": _join([i[2] for i in info], "bn"), "hi_loc": _join([i[3] for i in info], "hi"),
                   "hi_gen": _join([i[4] for i in info], "hi")}
            return set(names), say
        if topic["regions"]:
            reg = topic["regions"][0]
            info = REGIONS[reg]
            if reg == "abroad":
                names = {c for c in COUNTRIES if c != "India"}
            else:
                names = {c for c, v in COUNTRIES.items() if v[5] == reg}
            say = {"en": info[0], "bn_loc": info[1], "bn_gen": info[2], "hi_loc": info[3], "hi_gen": info[4]}
            return names, say
        return None, None

    def _filter(self, techs: List[str], places: Optional[set]) -> List[Dict[str, Any]]:
        out = []
        for c in self.cases:
            if techs and not all(t in c["tags"] for t in techs):
                continue
            if places is not None and c["country"] not in places:
                continue
            out.append(c)
        if techs and len(techs) > 1 and not out:   # "Java and Angular": fall back to any of them
            out = [c for c in self.cases if (c["tags"] & set(techs)) and (places is None or c["country"] in places)]
        if techs:   # projects where the technology is a main one (listed first on the website) come first
            out.sort(key=lambda c: min((c["tag_list"].index(t) for t in techs if t in c["tag_list"]), default=99))
        return out

    def route(self, text: str, record: Optional[Dict[str, str]], lang: str) -> Optional[Dict[str, Any]]:
        """
        Returns None when the question names no technology and no place. Otherwise:
          {"record": record to answer from (the matched one, or a new one listing the projects),
           "synthetic": bool, "suggestions": [upsell items], "label": "...", "reason": "..."}
        """
        if not self.ready:
            return None
        topic = detect(text)
        if not topic["techs"] and not topic["countries"] and not topic["regions"]:
            return None
        places, say = self._place(topic)
        techs = topic["techs"]
        if record is None and not topic["strong"] and techs and set(techs) <= _BROAD and places is None:
            return None                           # "Teacher educator mobile app": let the normal search find it
        hits = self._filter(techs, places)
        # A case study named by its own words comes first; on an unmatched question it is the answer
        q_tokens = {w.strip(".,?!।") for w in _clean(text).split()}
        named = [c for c in hits if c["unique_tokens"] & q_tokens]
        if len(named) == 1:
            hits = named + [c for c in hits if c is not named[0]]
        only = named[0] if len(named) == 1 else (hits[0] if len(hits) == 1 else None)
        if only is not None and (record is None or self.slug_of(record) not in {c["slug"] for c in hits}):
            if record is None or topic["strong"] or self.slug_of(record):
                record = only["record"]           # one case study fits: answer with its own full story
        b = _bucket(lang)
        tech_label = _join([TECHS[t][{"en": 0, "bn": 1, "hi": 2}[b]] for t in techs], lang) if techs else ""

        if not topic["intent"] and (record is not None or len(_clean(text).split()) > 3):
            return None                           # "Where is your office in India?" is not a project question
        matched_slug = self.slug_of(record)
        hit_slugs = [c["slug"] for c in hits]
        if record is None:
            keep = False
        else:
            # Does the matched row itself speak of this technology / place? (its tags, its questions)
            case = self.by_slug.get(matched_slug)
            own = detect(" | ".join((record.get(c) or "") for c in ("question", "question_bn", "question_hi", "technologies")))
            own_techs = set(own["techs"]) | (case["tags"] if case else set())
            own_places = set(own["countries"]) | ({case["country"]} if case and case["country"] else set())
            for reg in own["regions"]:
                own_places |= {c for c, v in COUNTRIES.items() if v[5] == reg} if reg != "abroad" else {c for c in COUNTRIES if c != "India"}
            mismatch = bool(set(techs) - own_techs) or bool(places is not None and not (own_places & places))
            is_case_row = (record.get("category") or "").strip().lower() == "case studies"
            if matched_slug and matched_slug in hit_slugs and (is_case_row or not topic["strong"]):
                keep = True                       # the matched case study fits the technology / place
            elif mismatch and (matched_slug or topic["strong"]):
                keep = False                      # matched a project of another technology / country
            elif len(techs) >= 3:
                keep = True                       # a row that lists a whole stack answers better than a list
            elif topic["regions"] == ["abroad"] and not topic["countries"] and not techs:
                keep = True                       # "international clients": the row's own answer is better
            else:
                keep = not (topic["strong"] and hits)
        reason = ("tech " + "+".join(techs) if techs else "") + (" place " + "/".join(sorted(places)) if places else "")

        if keep:
            first = None
            out_record = record
            synthetic = False
            pool = hits
        else:
            if not hits and not (techs and places is not None):
                return None                       # a technology we have no project for: normal path
            out_record, first = self._list_record(hits, techs, places, say, record)
            synthetic = True
            pool = hits

        exclude = {matched_slug} if keep else ({first} if first else set())
        another = synthetic or bool(matched_slug)
        suggestions = [self._item(c, tech_label, say, techs, lang, another) for c in pool if c["slug"] not in exclude]
        if not hits and techs and places is not None:   # nothing has both: offer one of each
            suggestions = ([self._item(c, tech_label, say, techs, lang, True) for c in self._filter(techs, None)[:2]]
                           + [self._item(c, tech_label, say, [], lang, True) for c in self._filter([], places)[:2]])
        if not suggestions and topic["countries"] and not techs:
            # the only project in that country was just shown: offer others from the same region
            regs = {COUNTRIES[c][5] for c in topic["countries"]} & set(REGIONS)
            for reg in sorted(regs):
                info = REGIONS[reg]
                say2 = {"en": info[0], "bn_loc": info[1], "bn_gen": info[2], "hi_loc": info[3], "hi_gen": info[4]}
                shown = exclude | set(hit_slugs)
                suggestions += [self._item(c, "", say2, [], lang, True) for c in self.cases
                                if c["region"] == reg and c["slug"] not in shown]
        suggestions = suggestions[:MAX_SUGGESTIONS]
        return {"record": out_record, "synthetic": synthetic, "suggestions": suggestions,
                "label": tech_label, "reason": reason.strip(), "hits": hit_slugs}

    # ------------------------------------------------------------------ wording
    def _item(self, case, tech_label, say, techs, lang, another=True) -> Dict[str, Any]:
        b = _bucket(lang)
        title = case["titles"][b] or case["titles"]["en"]
        if techs:
            pitch = {"en": "Would you like to see {a} {label} case study, the {title}?",
                     "bn": "আপনি কি {label} সংক্রান্ত আমাদের {a} কেস স্টাডি, {title}, দেখতে চান?",
                     "hi": "क्या आप {label} से जुड़ा हमारा {a} केस स्टडी, {title}, देखना चाहेंगे?"}[b]
        else:
            pitch = {"en": "Would you like to see {a} case study from {place}, the {title}?",
                     "bn": "আপনি কি {place} {a} কেস স্টাডি, {title}, দেখতে চান?",
                     "hi": "क्या आप {place} {a} केस स्टडी, {title}, देखना चाहेंगे?"}[b]
        a = {"en": ("another", "our"), "bn": ("আরেকটি", "একটি"), "hi": ("एक और", "एक")}[b][0 if another else 1]
        pitch = pitch.replace("{a}", a).replace("  ", " ")
        place = {"en": (say or {}).get("en", ""), "bn": (say or {}).get("bn_gen", ""), "hi": (say or {}).get("hi_gen", "")}[b]
        text = pitch.format(label=tech_label, title=title, place=place)
        return {"title": title, "link": case["link"], "kind": "casestudy", "pitch": text}

    def _list_record(self, hits, techs, places, say, record):
        """A dataset-style record (answer, answer_bn, answer_hi) that lists the matching case studies."""
        rec = {}
        answers = {}
        for b, col in (("en", "answer"), ("bn", "answer_bn"), ("hi", "answer_hi")):
            answers[col] = self._list_sentence(hits, techs, places, say, b)
        first = hits[0]["slug"] if hits else ""
        rec.update(answers)
        rec.update({"id": "topic", "category": "Case Studies", "link": hits[0]["link"] if hits else "",
                    "link_section": "", "recomemdated_casestudy": "",
                    "question": "", "question_bn": "", "question_hi": ""})
        return rec, first

    def _list_sentence(self, hits, techs, places, say, b) -> str:
        lang = {"en": "en-IN", "bn": "bn-IN", "hi": "hi-IN"}[b]
        idx = {"en": 0, "bn": 1, "hi": 2}[b]
        label = _join([TECHS[t][idx] for t in techs], lang) if techs else ""
        names = [c["titles"][b] or c["titles"]["en"] for c in hits[:MAX_LISTED]]
        n = len(hits)
        listed = _join(names, lang)
        loc = {"en": "in " + say["en"] if say else "", "bn": say["bn_loc"] if say else "", "hi": say["hi_loc"] if say else ""}[b]
        gen = {"en": say["en"] if say else "", "bn": say["bn_gen"] if say else "", "hi": say["hi_gen"] if say else ""}[b]

        if not hits:   # both a technology and a place were named, and no project has both
            alt_tech = self._filter(techs, None)
            alt_place = self._filter([], places)
            t_names = _join([c["titles"][b] or c["titles"]["en"] for c in alt_tech[:2]], lang)
            p_names = _join([c["titles"][b] or c["titles"]["en"] for c in alt_place[:2]], lang)
            if b == "en":
                s = f"Beas does not have a {label} case study {loc} yet."
                if t_names:
                    s += f" Its {label} projects include the {t_names}."
                if p_names:
                    s += f" Its projects {loc} include the {p_names}."
            elif b == "bn":
                s = f"{loc} বিয়াসের এখনও কোনো {label} সংক্রান্ত কেস স্টাডি নেই।"
                if t_names:
                    s += f" {label} সংক্রান্ত প্রজেক্টের মধ্যে আছে {t_names}।"
                if p_names:
                    s += f" {gen} প্রজেক্টের মধ্যে আছে {p_names}।"
            else:
                s = f"{loc} ब्यास का अभी कोई {label} केस स्टडी नहीं है।"
                if t_names:
                    s += f" {label} से जुड़े प्रोजेक्ट्स में {t_names} शामिल हैं।"
                if p_names:
                    s += f" {gen.replace(' का', ' के')} प्रोजेक्ट्स में {p_names} शामिल हैं।"
            return s

        if b == "en":
            what = f"{label} projects" if label else "projects"
            if n == 1:
                one = f"{label} project" if label else "project"
                return f"Beas has done one {one}{' ' + loc if loc else ''}, the {listed}."
            more = "including" if n > len(names) else "namely"
            return f"Beas has done {n} {what}{' ' + loc if loc else ''}, {more} the {listed}."
        if b == "bn":
            what = f"{label} সংক্রান্ত " if label else ""
            where = f"{loc} " if loc else ""
            if n == 1:
                return f"বিয়াস {where}{what}একটি প্রজেক্ট করেছে, {listed}।"
            more = "যার মধ্যে আছে" if n > len(names) else "সেগুলো হলো"
            return f"বিয়াস {where}{what}{_num(n, lang)}টি প্রজেক্ট করেছে, {more} {listed}।"
        what = f"{label} से जुड़े " if label else ""
        where = f"{loc} " if loc else ""
        if n == 1:
            what1 = f"{label} से जुड़ा " if label else ""
            return f"ब्यास ने {where}{what1}एक प्रोजेक्ट किया है, {listed}।"
        more = "जिनमें शामिल हैं" if n > len(names) else "ये हैं"
        return f"ब्यास ने {where}{what}{n} प्रोजेक्ट किए हैं, {more} {listed}।"
