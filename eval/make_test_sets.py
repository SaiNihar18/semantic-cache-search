"""Writes the hand-written test sets and samples the deep-text test.

Run from the project root:  python eval/make_test_sets.py
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT.parent))

from pipeline.prepare import read_posts  # noqa: E402

SEARCH = {
    "alt.atheism": ["what is the atheist position on the existence of god", "can morality exist without religion", "arguments against believing in a deity", "difference between strong and weak atheism", "is atheism itself a kind of faith"],
    "comp.graphics": ["how to convert between image file formats", "software for 3d rendering and ray tracing", "algorithm for drawing a polygon on screen", "where to find a gif or jpeg viewer", "computing the normal of a surface for shading"],
    "comp.os.ms-windows.misc": ["windows crashes with a general protection fault", "how to install a printer driver in windows", "managing memory settings for windows applications", "problems with truetype fonts in windows", "changing program manager icons and groups"],
    "comp.sys.ibm.pc.hardware": ["difference between ide and scsi hard drives", "how to set jumpers on a motherboard", "upgrading a 486 processor", "isa versus vesa local bus cards", "pc will not recognise the second floppy drive"],
    "comp.sys.mac.hardware": ["upgrading memory in a macintosh", "which monitor works with a mac quadra", "powerbook battery problems", "connecting an external scsi device to a mac", "is there an accelerator for the mac lc"],
    "comp.windows.x": ["how to write a motif widget", "x server display connection refused", "setting resources in xdefaults file", "drawing in an x11 window with xlib", "compiling x applications and missing libraries"],
    "misc.forsale": ["selling used computer equipment with shipping included", "car stereo for sale best offer", "comic books for sale", "looking to sell a camera and lenses", "video games for sale cheap"],
    "rec.autos": ["how to fix car brakes that squeal", "which sedan is most reliable", "manual versus automatic transmission", "engine burning oil what is wrong", "are dealer extended warranties worth it"],
    "rec.motorcycles": ["advice for a first motorcycle", "what helmet should a rider wear", "how to counter steer on a bike", "dog chasing me while riding", "cleaning and adjusting a motorcycle chain"],
    "rec.sport.baseball": ["who is the best pitcher this season", "how is batting average different from on base percentage", "yankees chances of winning the division", "should the designated hitter rule be abolished", "greatest home run hitters of all time"],
    "rec.sport.hockey": ["nhl playoff predictions", "who will win the stanley cup", "penalty calls by referees in hockey", "best goaltender in the league", "european players joining the nhl"],
    "sci.crypt": ["what is the clipper chip", "how secure is des encryption", "using pgp to encrypt email", "government key escrow and privacy", "how does public key cryptography work"],
    "sci.electronics": ["how to build a simple power supply circuit", "measuring voltage with an oscilloscope", "which resistor should i use with an led", "radar detector circuit operation", "soldering tips for printed circuit boards"],
    "sci.med": ["treatment for migraine headaches", "does msg cause health problems", "symptoms of a yeast infection", "diet for kidney stones", "is chiropractic care effective"],
    "sci.space": ["how do rockets reach orbit", "cost of a manned mission to mars", "hubble telescope repair mission", "space shuttle launch schedule", "could we build a base on the moon"],
    "soc.religion.christian": ["meaning of the resurrection for christians", "what does the bible say about baptism", "can christians be saved by faith alone", "understanding the doctrine of the trinity", "how should a christian pray"],
    "talk.politics.guns": ["does gun control reduce crime", "second amendment right to bear arms", "what happened at the waco compound", "carrying a concealed weapon for self defense", "proposed ban on assault weapons"],
    "talk.politics.mideast": ["history of the israeli palestinian conflict", "armenian genocide and turkey", "peace talks between israel and arab states", "israeli occupation of southern lebanon", "human rights in the gaza strip"],
    "talk.politics.misc": ["should taxes be raised to cut the deficit", "national health care proposal debate", "legalizing drugs and personal freedom", "gays serving in the military", "unemployment and government economic policy"],
    "talk.religion.misc": ["interpretation of the adam and eve story", "what is the nature of objective morality in religion", "debate about the death penalty and the bible", "are mormons considered christians", "claims made by cult leader david koresh"],
}

# (query a, query b) that ask the same thing: the cache SHOULD hit.
SAME = [
    ("how do rockets work", "how does a rocket work"), ("best graphics card for gaming", "which graphics card is best for games"),
    ("treatment for migraine", "how to treat migraine headaches"), ("what is the clipper chip", "explain the clipper chip"),
    ("how secure is des", "is des encryption safe"), ("how to fix squeaking brakes", "my car brakes squeal how do i fix them"),
    ("first motorcycle advice", "which bike should a beginner buy"), ("who will win the stanley cup", "stanley cup winner prediction"),
    ("does gun control reduce crime", "do gun laws lower crime rates"), ("meaning of the resurrection", "why is the resurrection important"),
    ("what is atheism", "define atheism"), ("how to convert image formats", "converting pictures from one file format to another"),
    ("windows keeps crashing", "why does windows crash all the time"), ("upgrade mac memory", "how to add ram to a macintosh"),
    ("ide vs scsi", "difference between ide and scsi drives"), ("sell my used computer", "selling a second hand pc"),
    ("how to reach orbit", "how do spacecraft get into orbit"), ("cost of going to mars", "how expensive is a mars mission"),
    ("hubble repair", "fixing the hubble space telescope"), ("how does public key encryption work", "explain public key cryptography"),
    ("encrypt email with pgp", "how to use pgp for secure mail"), ("engine burning oil", "why is my car using up oil"),
    ("manual or automatic transmission", "is stick shift better than automatic"), ("what helmet to buy", "recommend a motorcycle helmet"),
    ("how to countersteer", "what is counter steering on a motorcycle"), ("best pitcher this year", "who is the top pitcher this season"),
    ("designated hitter rule", "should baseball get rid of the dh"), ("best goalie in the nhl", "who is the greatest goaltender in hockey right now"),
    ("symptoms of kidney stones", "how do i know if i have a kidney stone"), ("is msg harmful", "does monosodium glutamate cause health problems"),
    ("build a power supply", "how to make a dc power supply circuit"), ("resistor for led", "what resistor value do i need for an led"),
    ("how to solder", "soldering tips for beginners"), ("second amendment meaning", "what does the second amendment protect"),
    ("what happened at waco", "explain the waco siege"), ("israel palestine history", "background of the israeli palestinian conflict"),
    ("armenian genocide", "turkish massacre of armenians"), ("national health care debate", "arguments over government health insurance"),
    ("raise taxes to cut deficit", "should taxes go up to reduce the budget deficit"), ("legalize drugs", "should drugs be made legal"),
    ("what is the trinity", "explain the doctrine of the trinity"), ("bible on baptism", "what does scripture teach about being baptised"),
    ("saved by faith alone", "is faith enough for salvation"), ("morality without god", "can you be moral without religion"),
    ("proof that god exists", "is there evidence for the existence of god"), ("ray tracing software", "programs for ray traced rendering"),
    ("x11 connection refused", "cannot open display in x windows"), ("motif widget tutorial", "how do i write a motif widget"),
    ("printer driver windows", "installing printer drivers on windows"), ("powerbook battery dies", "my powerbook battery does not last"),
    ("space shuttle schedule", "when is the next shuttle launch"), ("moon base", "can humans build a colony on the moon"),
    ("concealed carry for self defense", "carrying a hidden gun to protect yourself"), ("assault weapon ban", "proposal to outlaw assault rifles"),
    ("gays in the military", "should homosexuals be allowed to serve in the army"), ("upgrade 486 cpu", "how to replace a 486 processor with a faster one"),
    ("truetype font problem", "truetype fonts not working"), ("jpeg viewer", "program to view jpeg images"),
    ("how to clean a bike chain", "motorcycle chain maintenance"), ("most reliable sedan", "which family car breaks down the least"),
    ("home run record holders", "who hit the most home runs ever"), ("nhl referees bad calls", "complaints about hockey officiating"),
    ("key escrow privacy", "does key escrow threaten privacy"), ("use an oscilloscope", "how to measure signals with a scope"),
    ("chiropractor effective", "do chiropractors actually help"), ("yeast infection symptoms", "signs of a candida infection"),
    ("camera for sale", "i want to sell my camera"), ("video games for sale", "selling some used video games"),
    ("how to pray", "what is the right way to pray"), ("death penalty and bible", "does the bible support capital punishment"),
    ("are mormons christian", "is mormonism a christian religion"), ("who was david koresh", "tell me about david koresh"),
    ("gaza human rights", "human rights abuses in gaza"), ("unemployment policy", "what should the government do about joblessness"),
    ("scsi chain termination", "how to terminate a scsi chain"), ("xdefaults settings", "how to configure x resources"),
]

# Related but different questions: the cache should NOT hit.
DIFFERENT = [
    ("how do rockets work", "how much does a rocket launch cost"), ("best graphics card for gaming", "how to install a graphics card"),
    ("treatment for migraine", "what causes migraine"), ("what is the clipper chip", "who opposes the clipper chip"),
    ("how secure is des", "how fast is des"), ("how to fix squeaking brakes", "how much do new brakes cost"),
    ("first motorcycle advice", "motorcycle insurance for a first bike"), ("who will win the stanley cup", "history of the stanley cup trophy"),
    ("does gun control reduce crime", "how to buy a gun legally"), ("meaning of the resurrection", "date of the resurrection"),
    ("what is atheism", "what is agnosticism"), ("how to convert gif to jpeg", "how to convert jpeg to gif"),
    ("windows crashes on startup", "windows crashes when printing"), ("upgrade mac memory", "upgrade mac hard drive"),
    ("ide hard drive setup", "scsi hard drive setup"), ("selling a used computer", "buying a used computer"),
    ("how to reach orbit", "how to return from orbit"), ("cost of going to mars", "cost of going to the moon"),
    ("hubble repair mission", "hubble discoveries"), ("how does public key encryption work", "how does private key encryption work"),
    ("encrypt email with pgp", "is pgp legal to export"), ("engine burning oil", "how often to change engine oil"),
    ("manual transmission problems", "automatic transmission problems"), ("what helmet to buy", "are helmet laws a good idea"),
    ("how to countersteer", "how to brake safely on a motorcycle"), ("best pitcher this year", "best hitter this year"),
    ("designated hitter rule", "infield fly rule"), ("best goalie in the nhl", "best defenseman in the nhl"),
    ("symptoms of kidney stones", "diet to prevent kidney stones"), ("is msg harmful", "which foods contain msg"),
    ("build a power supply", "repair a power supply"), ("resistor for led", "capacitor for led"),
    ("how to solder", "how to desolder a chip"), ("second amendment meaning", "first amendment meaning"),
    ("what happened at waco", "what happened at ruby ridge"), ("israel palestine history", "israel lebanon war"),
    ("armenian genocide", "jewish holocaust"), ("national health care plan", "private health insurance plans"),
    ("raise taxes to cut deficit", "cut spending to cut deficit"), ("legalize drugs", "drug testing at work"),
    ("what is the trinity", "what is the eucharist"), ("bible on baptism", "bible on marriage"),
    ("saved by faith", "saved by good works"), ("morality without god", "science without god"),
    ("proof that god exists", "proof that god does not exist"), ("ray tracing software", "image scanning software"),
    ("x11 connection refused", "x11 fonts look wrong"), ("motif widget tutorial", "athena widget tutorial"),
    ("install printer driver", "install sound card driver"), ("powerbook battery", "powerbook screen"),
    ("space shuttle launch", "space shuttle landing"), ("moon base", "space station"),
    ("concealed carry permit", "hunting license"), ("assault weapon ban", "handgun waiting period"),
    ("gays in the military", "women in the military"), ("upgrade 486 cpu", "overheating 486 cpu"),
    ("truetype font problem", "postscript font problem"), ("jpeg viewer", "mpeg player"),
    ("clean motorcycle chain", "replace motorcycle tires"), ("most reliable sedan", "fastest sports car"),
    ("home run record", "strikeout record"), ("nhl playoff schedule", "nhl draft picks"),
    ("key escrow", "digital signature"), ("use an oscilloscope", "use a multimeter"),
    ("chiropractor effective", "acupuncture effective"), ("yeast infection symptoms", "sinus infection symptoms"),
    ("camera for sale", "camera repair"), ("video games for sale", "video game cheats"),
    ("how to pray", "how to fast"), ("death penalty and bible", "abortion and bible"),
    ("are mormons christian", "are catholics christian"), ("who was david koresh", "who was jim jones"),
    ("gaza human rights", "bosnia human rights"), ("unemployment policy", "immigration policy"),
    ("scsi chain termination", "scsi id conflicts"), ("xdefaults settings", "xinitrc settings"),
]


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(name, len(data))


write("search_queries.json", [{"query": q, "category": c} for c, qs in SEARCH.items() for q in qs])
write("cache_pairs.json",
      [{"a": a, "b": b, "same": True} for a, b in SAME] + [{"a": a, "b": b, "same": False} for a, b in DIFFERENT])

# Deep-text test: a 25-word span taken from AFTER word 250 of a long post.
df = pd.read_csv("data/processed/newsgroups_clustered.csv", usecols=["doc_id", "clean_text"])
rng = random.Random(42)
# The original file of each post, which stays the same when the data is rebuilt
source = {doc_id: f"{category}/{name}" for doc_id, category, name, _ in read_posts()}
long_posts = [(int(d), t.split()) for d, t in zip(df.doc_id, df.clean_text.astype(str)) if len(t.split()) >= 300]
deep = []
for doc_id, words in rng.sample(long_posts, min(300, len(long_posts))):
    start = rng.randrange(250, len(words) - 25)
    deep.append({"query": " ".join(words[start:start + 25]), "source_file": source[doc_id]})
write("deep_text.json", deep)
