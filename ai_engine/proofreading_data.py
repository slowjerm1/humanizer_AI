"""Word lists for the offline proofreader.

Rules only fire on words listed here, so a word that is missing means a missed
mistake, never a wrong correction. Extend the lists to widen coverage.
"""

from __future__ import annotations


def _w(text: str) -> frozenset[str]:
    return frozenset(text.split())


def _pairs(text: str) -> dict[str, str]:
    result = {}
    for item in text.replace("\n", " ").split(";"):
        if item.strip():
            wrong, right = item.split("=")
            result[wrong.strip()] = right.strip()
    return result


# Frequent misspellings whose correction should not depend on a statistical guess.
MISSPELLINGS = _pairs("""
teh=the; hte=the; loosing=losing; planing=planning; medias=media; educations=education; pollutions=pollution; acess=access; costumer=customer; costumers=customers; adn=and; nad=and; thier=their; recieve=receive; recieved=received; recieves=receives;
recieving=receiving; definately=definitely; definatly=definitely; definetly=definitely; defiantely=definitely;
goverment=government; goverments=governments; governement=government; seperate=separate; seperated=separated;
seperately=separately; seperation=separation; occured=occurred; occuring=occurring; occurence=occurrence;
occurances=occurrences; untill=until; wich=which; whcih=which; becuase=because; becouse=because; becasue=because;
beacuse=because; beleive=believe; beleived=believed; belive=believe; freind=friend; freinds=friends;
wierd=weird; alot=a lot; aswell=as well; infact=in fact; inspite=in spite; eachother=each other;
everytime=every time; highschool=high school; incase=in case; atleast=at least; 
noone=no one; moreso=more so; nevertheles=nevertheless; neccessary=necessary; necesary=necessary;
neccesary=necessary; accomodate=accommodate; accomodation=accommodation; acommodation=accommodation;
accross=across; acheive=achieve; acheived=achieved; achive=achieve; acheivement=achievement;
adress=address; adresses=addresses; agressive=aggressive; aquire=acquire; aquired=acquired; arguement=argument;
arguements=arguments; assasination=assassination; basicly=basically; begining=beginning; benifit=benefit;
benifits=benefits; benefical=beneficial; buisness=business; busness=business; bussiness=business;
calender=calendar; catagory=category; cheif=chief; collegue=colleague; collegues=colleagues; comming=coming;
commited=committed; commitee=committee; comittee=committee; comparision=comparison; completly=completely;
concious=conscious; consensous=consensus; consistant=consistent; convinient=convenient; convienient=convenient;
curiculum=curriculum; decison=decision; dependance=dependence; developement=development; diffrent=different;
diferent=different; dificult=difficult; difficulity=difficulty; dilema=dilemma; disapoint=disappoint;
dissapear=disappear; dissapoint=disappoint; dissapointed=disappointed; embarass=embarrass; embarassing=embarrassing;
enviroment=environment; enviromental=environmental; enviroments=environments; enviornment=environment;
exagerate=exaggerate; excellant=excellent; excercise=exercise; existance=existence; experiance=experience;
experiances=experiences; explaination=explanation; facinating=fascinating; finaly=finally; foriegn=foreign;
foward=forward; futher=further; fourty=forty; garantee=guarantee; gaurantee=guarantee; grammer=grammar; greatful=grateful;
happend=happened; harrassment=harassment; hygene=hygiene; hygeine=hygiene; immediatly=immediately;
immediatley=immediately; importent=important; independant=independent; independance=independence;
inteligence=intelligence; intresting=interesting; intrested=interested; knowlege=knowledge; knowlegde=knowledge;
langauge=language; lenght=length; liason=liaison; libary=library; lisence=licence; maintainance=maintenance;
maintenence=maintenance; managment=management; millenium=millennium; mispell=misspell; mispelled=misspelled;
naturaly=naturally; noticable=noticeable; occassion=occasion; occassionally=occasionally;
offical=official; oppertunity=opportunity; oportunity=opportunity; opportunites=opportunities;
paralel=parallel; parliment=parliament; particulary=particularly; peice=piece; peices=pieces; peopel=people;
poeple=people; performence=performance; persistant=persistent; personaly=personally; persue=pursue;
politican=politician; posession=possession; possable=possible; posible=possible; potatos=potatoes;
prefered=preferred; preffered=preferred; privelege=privilege; priviledge=privilege; probaly=probably;
probelm=problem; proffesional=professional; proffesor=professor; pronounciation=pronunciation;
publically=publicly; questionaire=questionnaire; realy=really; reccomend=recommend; recomend=recommend;
recomended=recommended; recommanded=recommended; refered=referred; refering=referring; relevent=relevant;
religous=religious; repitition=repetition; resturant=restaurant; restaraunt=restaurant; rythm=rhythm;
sieze=seize; similiar=similar; similer=similar; sincerly=sincerely; speach=speech; strenght=strength; strenghts=strengths;
studing=studying; succesful=successful; successfull=successful; sucessful=successful; succes=success; sucess=success;
suprise=surprise; suprised=surprised; surley=surely; tommorow=tomorrow; tommorrow=tomorrow; tomatos=tomatoes;
tounge=tongue; truely=truly; twelth=twelfth; unfortunatly=unfortunately; unfortunatelly=unfortunately;
usally=usually; usualy=usually; vaccum=vacuum; vegatable=vegetable; vehical=vehicle; wether=whether;
wheather=weather; writen=written; writting=writing; yeild=yield; youre=you're; dont=don't; doesnt=doesn't;
didnt=didn't; isnt=isn't; arent=aren't; wasnt=wasn't; werent=weren't; hasnt=hasn't; havent=haven't; hadnt=hadn't;
couldnt=couldn't; shouldnt=shouldn't; wouldnt=wouldn't; cant=can't; theyre=they're; theyve=they've; youve=you've;
ive=I've; im=I'm; thats=that's; whats=what's; theres=there's; shes=she's; heres=here's;
""")

# Correct words the bundled frequency list does not know. Stored in base form.
EXTRA_WORDS = _w("""
dataset metadata blockchain smartphone website webpage chatbot workflow cybersecurity microfinance wellbeing
preprocess biodiversity podcast emoji hashtag selfie livestream vlog blog blogger influencer cryptocurrency bitcoin
fintech edtech startup fundraise fundraiser touchpoint cloud onboarding offboarding covid coronavirus pandemic
lockdown vaccine telehealth telemedicine ecotourism agribusiness smallholder agrochemical agroforestry aquaculture
decolonise decolonize intersectionality neoliberal neoliberalism heteronormative pedagogy pedagogical andragogy
constructivist constructivism epistemology epistemological ontology ontological positivism positivist interpretivism
interpretivist hermeneutic phenomenology ethnography ethnographic autoethnography triangulation generalisability
generalizability operationalise operationalize conceptualise conceptualize contextualise contextualize
problematise problematize stakeholder shareholder policymaker policymaking lawmaker decisionmaker datapoint
backend frontend middleware api app smartwatch wearable drone geospatial genomic genome proteomic microbiome
antimicrobial comorbidity epidemiological reproducibility interoperability scalability explainability
classifier tokenizer embedding transformer hyperparameter backpropagation overfit overfitting regularization
regularisation dropout softmax autoencoder multimodal multilingual monolingual bilingual translanguaging
programme analyse analyser catalyse paralyse judgement whilst amongst learnt burnt spelt dreamt towards
sociopolitical socioeconomic sociotechnical counterargument counterproductive outperform upskill reskill
gamification gamify teleconference videoconference zoom google facebook instagram whatsapp tiktok youtube
twitter linkedin wikipedia uber airbnb netflix amazon microsoft python javascript typescript linux android iphone
ios kente jollof fufu banku kenkey waakye trotro cedi pesewa akwaaba galamsey okada harmattan susu
advisor adviser healthcare childcare daycare eldercare caregiver caregiving coursework groupwork teamwork
facto versa vitro vivo situ priori posteriori hoc quo alia capita vis verbatim manga anime
hackathon webinar ebook paywall dropdown login logout signup backup setup plugin firmware chipset
""")

NATIONALITIES = _w("""
african american english british french german spanish italian portuguese chinese japanese korean indian russian
arabic ghanaian nigerian kenyan ethiopian egyptian moroccan senegalese ivorian ugandan tanzanian zambian
canadian australian european asian mexican brazilian turkish greek dutch swedish norwegian danish finnish polish
irish scottish welsh pakistani bangladeshi vietnamese thai indonesian malaysian christian muslim islamic jewish
catholic protestant buddhist hindu
""") - {"polish"}

PLACES = _w("""
africa europe asia america england britain france germany spain italy portugal china japan korea india russia ghana
nigeria kenya ethiopia egypt morocco senegal uganda tanzania zambia zimbabwe canada australia mexico brazil
greece sweden norway denmark finland poland ireland scotland wales pakistan bangladesh vietnam thailand
indonesia malaysia accra kumasi tamale lagos abuja nairobi cairo london paris berlin madrid rome tokyo beijing
""") - {"china", "turkey", "wales"}

CALENDAR = _w("""
monday tuesday wednesday thursday friday saturday sunday january february april june july august september
october november december
""") - {"august"}

# Countable nouns, singular. Agreement rules only use nouns listed here.
_NOUNS = """
student teacher child man woman person boy girl friend parent worker farmer doctor nurse patient lecturer professor
researcher scientist engineer manager leader member citizen user customer client visitor participant respondent
author writer reader player artist expert official politician employee employer colleague neighbour neighbor
country city town village community school university college hospital company organisation organization institution
government family team group class course subject lesson lecture exam test question answer problem solution issue
challenge opportunity idea opinion reason cause effect result finding conclusion method approach theory model system
process strategy policy law rule right duty role task goal objective aim plan project program programme activity event
study survey experiment sample variable factor figure table chart graph article book paper report essay chapter
paragraph sentence word letter language story poem song film movie game picture image photo computer phone laptop
machine tool device app website platform network car bus train plane bicycle road street house building room door
window chair desk bed kitchen office shop market bank restaurant hotel farm field garden tree plant flower
animal dog cat bird cow goat sheep fish insect river lake sea ocean mountain island forest beach
day week month year hour minute second morning evening night century decade moment period
number amount level rate percentage price cost benefit advantage disadvantage difference similarity change
example case fact detail part section page type kind form way step stage point place area region location
skill job career business product service resource source tax loan fee salary
disease symptom treatment medicine drug vaccine body hand eye leg arm heart brain habit
decision choice mistake error risk threat danger law crime court judge lawyer election vote party leader
culture tradition religion belief value attitude behaviour behavior relationship experience memory dream
complaint benefit phone message email letter meeting interview conversation discussion debate argument speech
word name title topic theme concept term definition assumption hypothesis dataset file folder page link password
trip journey holiday ticket passport flight station airport bridge building tower statue museum library
meal vegetable fruit apple orange banana egg bottle cup plate knife shirt shoe dress hat bag box coin note
engineer driver pilot singer dancer actor musician director minister president king queen chief elder
requirement recommendation suggestion improvement increase decrease trend pattern feature function
challenge barrier obstacle weakness strength consequence impact factor condition situation circumstance
weapon war battle soldier nation border language accent
"""
IRREGULAR_PLURALS = {
    "child": "children", "man": "men", "woman": "women", "person": "people", "life": "lives",
    "sheep": "sheep", "fish": "fish", "foot": "feet", "tooth": "teeth", "mouse": "mice",
}


def _plural(noun: str) -> str:
    if noun in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[noun]
    if noun.endswith("y") and noun[-2] not in "aeiou":
        return noun[:-1] + "ies"
    if noun.endswith(("s", "x", "z", "ch", "sh")):
        return noun + "es"
    if noun in {"hero", "potato", "tomato", "echo"}:
        return noun + "es"
    return noun + "s"


PLURALS = {noun: _plural(noun) for noun in _w(_NOUNS) if noun not in {"sheep", "fish"}}
PLURALS["theory"], PLURALS["analysis"] = "theories", "analyses"
SINGULARS = {plural: noun for noun, plural in PLURALS.items()}
# "the team are", "a number of", "the majority are": both agreements occur.
COLLECTIVE = _w("team group family government class company number majority party staff percentage amount "
                "school university community college bank band crew police couple pair range variety part rest")

# Uncountable nouns that learners often make plural.
UNCOUNTABLE = _pairs("""
informations=information; advices=advice; equipments=equipment; furnitures=furniture; homeworks=homework;
knowledges=knowledge; luggages=luggage; baggages=baggage; softwares=software; hardwares=hardware;
feedbacks=feedback; sceneries=scenery; machineries=machinery; vocabularys=vocabulary; childrens=children;
mens=men; womens=women; womans=women; peoples'=people's; persones=people; sheeps=sheep; deers=deer; fishs=fish;
trainings=training; jewelries=jewelry; jewelleries=jewellery; slangs=slang; poetries=poetry; traffics=traffic
""")
UNCOUNTABLE_SINGULAR = _w("information advice equipment furniture homework knowledge luggage baggage software "
                          "hardware feedback scenery machinery research evidence traffic progress")

# Verbs: base form. Irregular ones carry past and participle.
IRREGULAR = {
    base: (past, participle)
    for base, past, participle in (
        item.split() for item in """
be was been;become became become;begin began begun;break broke broken;bring brought brought;build built built;
buy bought bought;catch caught caught;choose chose chosen;come came come;do did done;draw drew drawn;drink drank drunk;
drive drove driven;eat ate eaten;fall fell fallen;feel felt felt;fight fought fought;find found found;fly flew flown;
forget forgot forgotten;get got got;give gave given;go went gone;grow grew grown;have had had;hear heard heard;
hide hid hidden;hold held held;keep kept kept;know knew known;leave left left;lose lost lost;make made made;
mean meant meant;meet met met;pay paid paid;ride rode ridden;rise rose risen;run ran run;say said said;see saw seen;
sell sold sold;send sent sent;show showed shown;sing sang sung;sit sat sat;sleep slept slept;speak spoke spoken;
spend spent spent;stand stood stood;steal stole stolen;swim swam swum;take took taken;teach taught taught;tell told told;
think thought thought;throw threw thrown;understand understood understood;wear wore worn;win won won;write wrote written
""".replace("\n", "").split(";")
    )
}
_REGULAR = _w("""
accept achieve affect agree allow answer appear apply argue arrive ask attend avoid believe belong call care carry
cause change check claim clean close collect compare complain consider contain continue contribute cook create cry
decide depend describe develop die disagree discover discuss enjoy ensure enter examine exist expect explain explore
express face fail finish focus follow happen hate help hope identify imagine improve include increase influence
introduce involve join jump laugh learn lie like listen live look love manage maintain measure mention move need
notice occur offer open own pass perform plan play possess prefer prepare prevent produce protect prove provide reach
realise realize receive recognise recognize reduce refer reflect relate remain remember remove represent require
return seem serve share smile solve spread start stay stop study suffer suggest support suppose talk treat travel try
turn understand use visit wait walk want warn wash watch wish work worry
""") - {"spread", "understand"}


def third_person(base: str) -> str:
    if base == "have":
        return "has"
    if base == "be":
        return "is"
    if base.endswith("y") and base[-2] not in "aeiou":
        return base[:-1] + "ies"
    if base.endswith(("s", "x", "z", "ch", "sh", "o")):
        return base + "es"
    return base + "s"


_DOUBLED = {"stop": "stopp", "plan": "plann", "prefer": "preferr", "occur": "occurr", "refer": "referr"}


def past(base: str) -> str:
    if base in IRREGULAR:
        return IRREGULAR[base][0]
    if base.endswith("e"):
        return base + "d"
    if base.endswith("y") and base[-2] not in "aeiou":
        return base[:-1] + "ied"
    return _DOUBLED.get(base, base) + "ed"


def gerund(base: str) -> str:
    if base == "be":
        return "being"
    if base in {"die", "lie"}:
        return base[:-2] + "ying"
    doubled = {"begin", "forget", "get", "run", "sit", "swim", "win"}
    if base in doubled:
        return base + base[-1] + "ing"
    if base.endswith("e") and not base.endswith("ee"):
        return base[:-1] + "ing"
    return _DOUBLED.get(base, base) + "ing"


VERBS = _REGULAR | frozenset(IRREGULAR)
THIRD_TO_BASE = {third_person(verb): verb for verb in VERBS}
PAST_TO_BASE = {past(verb): verb for verb in VERBS}
PAST_TO_PARTICIPLE = {
    forms[0]: forms[1] for forms in IRREGULAR.values() if forms[0] != forms[1] and forms[0] != "was"
}
PAST_TO_PARTICIPLE.pop("showed")  # "have showed" is accepted
GERUND_TO_BASE = {gerund(verb): verb for verb in VERBS}
# Same spelling for the base and the past or participle, or a common noun, so
# "to found", "to felt", "will wear" cannot be judged from the form alone.
AMBIGUOUS_PAST = _w("found left felt saw lay ground wound bound read put set let cut")

COMPARATIVES = _w("""
better worse easier bigger smaller faster slower cheaper higher lower stronger weaker larger older younger happier
harder simpler safer healthier richer poorer cleaner longer shorter greater closer earlier
""")
SUPERLATIVES = _w("best worst easiest biggest smallest fastest slowest cheapest highest lowest strongest weakest "
                  "largest oldest youngest happiest hardest simplest safest healthiest richest poorest cleanest "
                  "longest shortest greatest closest earliest")

# Subjects that always take a singular verb.
UNCOUNTABLE_SUBJECTS = _w("""
education information knowledge water money health technology research pollution poverty corruption unemployment
advice equipment furniture homework news music traffic electricity air food happiness love success science
mathematics economics politics physics violence transportation transport tourism agriculture communication
""") - {"love", "food"}
