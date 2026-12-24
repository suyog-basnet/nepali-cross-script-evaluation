# -*- coding: utf-8 -*-
"""
Creates drafts.csv and manual_review_reasons.csv.

IMPORTANT: every generated text below is an unverified draft, NOT written by a human
annotator. Nothing here is human verified. Entries are keyed by the position of the
group in the source file (order of first appearance of group_id); the script converts
that position to group_id so the output files are keyed by group_id.

Each entry: (idx, src, devanagari, romanized, code_mixed, note)
  src = which field is the ORIGINAL source text ('dev', 'rom' = Romanized Nepali with no
        real English switching, 'cm' = already contains English switching).
  The field for src is None (taken verbatim from the source file by the pipeline).
Conventions used for generated text:
  * Romanized: informal lower-case Latin transliteration (ramro, chha, dherai ...).
    Naturalised loanwords (video, camera, sir) may remain.
  * Code-mixed: Romanized Nepali with intra/inter-sentential English words. (Assumption:
    code-mixed is written in Latin script, matching the 'code_mixed_*' source rows.)
"""
import pandas as pd

D = [
 # ---- Devanagari-source groups -------------------------------------------------
 (1,'dev',None,"Maya sadhai niswarth garinchha.","Maya sadhai selfless garinchha.",""),
 (5,'dev',None,"Ganesh Nepali ko ghatana le stabdha banayeko chha.","Ganesh Nepali ko incident le shocked banayeko chha.",""),
 (8,'dev',None,"Gyalpo Lhosar ko awasar ma hardik shubhakamana tashi delek","Gyalpo Lhosar ko occasion ma hardik best wishes tashi delek",""),
 (13,'dev',None,"15 barsa pachhi Rolpa ma aayeko chhu.","15 years pachhi Rolpa ma aayeko chhu.",""),
 (16,'dev',None,"Adarniya dai purba sabhamukh Damannath Dhungana ko nidhan ko khabar le stabdha bhayeko chhu.","Respected dai former speaker Damannath Dhungana ko demise ko news le shocked bhayeko chhu.",""),
 (21,'dev',None,"number 1 team sanga number 15 team le pahilo patak kheleko ho.","number 1 team sanga number 15 team le first time kheleko ho.",""),
 (27,'dev',None,"pratiksha ali lamo bhayeko jarur ho.","wait ali lamo bhayeko jarur ho.",""),
 (32,'dev',None,"dherai ramro khabar, Sarbochcha Adalat le Emale ko galat kadam sachyauna khojeko chha.","dherai good news, Supreme Court le Emale ko wrong step sachyauna khojeko chha.","politically loaded; sentiment is toward the event, check label"),
 (35,'dev',None,"hardik badhai tatha safal karyakal ko shubhakamana","hardik congratulations ra successful tenure ko shubhakamana",""),
 (45,'dev',None,"Asar 15 tatha rastriya dhan diwas ko hardik shubhakamana.","Asar 15 ra National Dhan Diwas ko hardik best wishes.",""),
 (46,'dev',None,"ajabata suru bhayeko madhyamik shiksha pariksha ma sahabhagi sampurna bhai bahini haru lai hardik shubhakamana byakta garchhu.","aajbata start bhayeko secondary education exam ma participate garne sabai bhai bahini haru lai hardik best wishes dinchhu.",""),
 (48,'dev',None,"Nirbachan Aayog ka pratham pramukh aayukta tatha purba mantri Surendra Bahadur Basnet ko nidhan ko khabar le dukhi bhayeko chhu.","Election Commission ka first Chief Commissioner tatha former minister Surendra Bahadur Basnet ko demise ko news le dukhi bhayeko chhu.","condolence: label 'negative' = sadness, check label policy"),
 (63,'dev',None,"Rastriya Sabha ma nirbachit hunubhayeka neta Krishna Prasad Sitaula sahit sampurna lai hardik badhai evam safal karyakal ko shubhakamana","National Assembly ma elected hunubhayeka neta Krishna Prasad Sitaula sahit sabai lai hardik congratulations ra successful tenure ko shubhakamana",""),
 (64,'dev',None,"aajdekhi Shree Swasthani Bratakatha prarambha bhayeko chha.","aajdekhi Shree Swasthani Bratakatha start bhayeko chha.",""),
 (65,'dev',None,"Durga mata le hami sabai ko kalyan garun.","Durga Mata le hami sabai ko welfare garun.",""),
 (67,'dev',None,"dharmik sahishnuta ra samajik sadbhav kayam rakhau.","religious tolerance ra social harmony kayam rakhau.",""),
 # ---- Romanized / code-mixed source groups ---------------------------------------
 (77,'rom',"दामी लाग्यो, मज्जाले हाँसे।",None,"Awesome lagyo, majjale hase","'dami' is slang for great; 'awesome' substitution is an assumption"),
 (81,'rom',"सबैले फोहोर महानगर कार्यालयको अगाडि नै ल्याएर फालिदिए हुन्छ।",None,"Sabai le fohor mahanagar office ko agadi nai lyayera dump gardiye huncha.","suggestion expressing anger; negative label plausible but check"),
 (84,'rom',"विकाश खड्का कहाँ छौ? मैले खोज्दै छु।",None,"Bikash Khadka kaha chau? maile search gardai chhu.","source grammar 'kaha ho xau' is odd; read as 'where are you'"),
 (88,'rom',"हर्के पनि बिग्रियो अब।",None,"Harke pani spoil bhayo aba.","assumes 'Harke' is a person's name"),
 (94,'rom',"किन पागल भएको होला हे प्रभु।",None,"Kina crazy bhako hola hey prabhu.",""),
 (99,'cm',"पृष्ठभूमि गीतको नाम के हो?","pristhabhumi geet ko naam k ho?",None,""),
 (105,'rom',"तपाईंहरूको जोडी साह्रै मन पर्छ।",None,"Tapai haru ko couple sarai like lagchha.",""),
 (107,'cm',"दामी छ प्रेमकथा।","dami chha prem katha.",None,""),
 (108,'cm',"दाइ तिमीले भिडियोका लागि कुन क्यामेरा प्रयोग गर्छौ?","dai timile kun camera prayog garchau video ko lagi",None,"camera/video are naturalised loanwords and remain in the romanized version"),
 (115,'cm',"बच्चाबच्चीहरू पढ्ने उमेरमा प्रेम-ट्रेम गर्दै बस्छन्। तमाशा देखाउँदै बस।","bachha bachhi haru padhne umer ma prem-trem gardai baschhan. tamasha dekhaudai basa.",None,"sarcastic tone; 'love sove' rendered as 'prem-trem'"),
 (119,'rom',"धेरै माया छ है भाइबहिनी।",None,"Dherai love chha hai bhai bahini.",""),
 (120,'cm',"दिदीको आवाज राम्रो छ।","Didi ko aawaj ramro chha.",None,""),
 (124,'rom',"ला त्यसो भए एउटा गीत गाउनुस्।",None,"La teso bhaye euta song gaunus.","near-duplicate source in another group (see review file)"),
 (126,'cm',"मलाई पनि काठमाडौं मनै पर्दैन, किनमेल गर्न एक दिन छुट्ट्याउनुपर्छ।","malai ni Kathmandu manai pardaina, kinmel garna ek din chhuttyaunu parchha.",None,"'ktm' read as Kathmandu"),
 (134,'cm',"कक्षा १० मा त मलाई प्रेम भन्ने नि थाहा थिएन यार 😅","kaksha 10 ma ta malai prem bhanne ni thaha thiyena yar 😅",None,""),
 (148,'cm',"जे भए पनि मान्छे एकदमै मस्त हो यार।","j bhayepani manchhe ekdamai mast ho yar.",None,"'last cool' read as 'really cool'"),
 (150,'cm',"यो अन्तर्वार्ता २४ घण्टा दिनभरि पनि हेर्न सकिने रहेछ।","yo antarbarta 24 ghanta din bhari pani hera sakine rahechha.",None,""),
 (151,'cm',"धन्यवाद टीका सर, यति राम्रो अन्तर्वार्ताका लागि।","dhanyabad Tika sir, yati ramro antarbarta ko lagi.",None,""),
 (161,'cm',"मेरो गीतमा सुमित जीको खतरा नाच छ, हेर्नुहोला, धन्यवाद सुमित जी, तपाईं धेरै विनम्र र असल हुनुहुन्छ।","mero geet ma Sumit ji ko khatra nach chha, hernuhola, dhanyabad Sumit ji, tapai dherai binamra ra asal hunuhunchha.",None,"English clause 'humble and nice' rendered as binamra/asal"),
 (165,'cm',"अस्पताल आउन डा. साहेबलाई कसरी भेट्न सकिन्छ? सम्पर्क नम्बर पाउन।","aspatal aauna dr sahab lai kasari bhetna sakincha? sampark number pauna.",None,""),
 (173,'cm',"जे नि बोल्न पाइयो भन्दै म… तपाईं त एक हास्यकलाकार मात्र हुनुहुन्छ। तपाईंलाई लाज लागोस्।","j ni bolne payo bhandai ma… tapai ta ek hasyakalakar matra hunuhunchha. tapai lai lajja lagos.",None,""),
 (175,'rom',"धेरै राम्रो कार्यक्रम। धन्यवाद सर।",None,"dherai ramro program. thank you sir.",""),
 (177,'cm',"जोडी एकदमै मिलेको छ, हिरो हिरोइनभन्दा कम छैन, शुभकामना।","jodi ekdamai mileko chha, hero heroin bhanda kam chhaina, shubhakamana.",None,""),
 (180,'rom',"एकदमै मन पर्छ यो कार्यक्रम मलाई।",None,"akdum like lagchha yo program malai.",""),
 (184,'cm',"संसारले नेपाललाई सम्मान गर्छ ❤🇳🇵","sansar le Nepal lai samman garchha ❤🇳🇵",None,""),
 (191,'cm',"सञ्जीव बस्तोला राम्रो कलाकार हो कि होइन? तपाईंहरू हो वा होइनमा टिप्पणी गर्नुहोस्।","Sanjeev Bastola ramro kalakar ho ki hoina? tapai haru ho ya hoina ma tippani garnuhos.",None,"poll question; neutral label plausible"),
 (213,'rom',"माया त माया हो नि 😍💓♥️♥️♥️♥️♥️♥️🌹",None,"love ta love ho ni 😍💓♥️♥️♥️♥️♥️♥️🌹","emoji-driven positive; meaning of 'mayata maya ho ni' is loose"),
 (214,'cm',"बनेकै चिज बनाएर के गर्न खोजेको होला, बकवास।","banekai chij banayera k garna khojeko hola, bakwas.",None,"'bullshit' rendered as 'bakwas'"),
 (221,'cm',"भाउजू र भाउजूको बुवा एकै जस्तै मुहार","bhauju ra bhaujuko buwa ek jastai muhar",None,""),
 (239,'cm',"बिचरा प्रहरीहरूले त आफ्नो कर्तव्य निभाउँदै छन्।","bichara prahari haru le ta aafno kartabya nibhaudai chha.",None,"'bichara' carries sympathy; neutral label should be checked"),
 (244,'rom',"यो दिदी अलि बढी बोलिन्।",None,"yo didi alli over bolin.",""),
 (245,'cm',"दामी काम गर्नुभयो सुरेश बीके, धन्यवाद।","dami kam garnu bhayo Suresh BK, dhanyabad.",None,""),
 (250,'cm',"विश्वास नै लाग्दैन.. कति मीठो स्वर बुवा र नानुको.. नेपाली हुनुमा गर्व छ..","bishwas nai lagdaina.. kati mitho swor buwa ra nanu ko.. nepali hunuma garva chha..",None,""),
 (254,'cm',"दुर्गेश सरको आवाज र अभिनय उत्कृष्ट छ।","Durgesh sir ko aawaj ra abhinay utkrishta chha.",None,"'viocal' read as 'vocal'"),
 (263,'rom',"म जन्मेको देश कति गरिब!!!",None,"ma janmeko country kati poor!!!",""),
 (279,'cm',"साह्रै राम्रो 💓 राम्रो गीत","sarai ramro 💓 ramro geet",None,""),
 (286,'rom',"सुजन सर हजुरको कामलाई सलाम छ 💯❤️💯",None,"Sujan sir hajur ko work lai salute xa 💯❤️💯",""),
 (290,'cm',"मलाई त यो मान्छे हेर्दा उदास देखिन्छ।","malai ta yo manchhe herda udas dekhincha.",None,"'mali tw' read as 'malai ta'"),
 (296,'rom',"सत्यको जित अवश्य हुन्छ।",None,"satya ko jit surely huncha.",""),
 (306,'cm',"राम्रो काम ❤। नेपालमा परिवर्तन हुनुपर्छ।","ramro kam ❤. Nepal ma paribartan hunu parchha.",None,""),
 (324,'cm',"पत्रकार भनेको यस्तो हुनुपर्छ, राम्रो काम।","patrakar bhaneko yasto hunuparchha, ramro kam.",None,""),
 (342,'rom',"अपिल त्रिपाठी कता गयो अचेल?",None,"Apil Tripathi lately kata gayo?",""),
 (353,'cm',"डा. साहेबको क्लिनिक कहाँ छ?","dr. sahab ko upachar kendra kata chha?",None,""),
 (384,'rom',"साह्रै मिलेको जोडी 👏❤️❤️",None,"sarai well matched jodi 👏❤️❤️",""),
 (387,'cm',"पुरस्कार पाएकोमा म धेरै खुसी र गर्वित छु 😄","puraskar paeko ma ma dherai khusi ra garvit chhu 😄",None,""),
 (402,'cm',"तिमीलाई देखेर मनैबाट ऊर्जा आउँछ, भगवान्ले तिमीलाई आशीर्वाद दिऊन्।","timilai dekhera man baatai urja aaucha, bhagwan le timilai ashirbad diun.",None,""),
 (412,'cm',"भरत दाहाल हजुरको अन्तर्राष्ट्रिय विश्लेषण मन पर्छ।","Bharat Dahal hajur ko antarrastriya bishleshan man parchha.",None,""),
 (415,'cm',"इलिजाको बोली कति मीठो, अनि प्यारी छोरी पनि 👌🏽❤️","Iliza ko bolai kati mitho, ani pyari chori ni 👌🏽❤️",None,""),
 (443,'cm',"घुमफिर गर्ने ठाउँ थाहा छैन रे।","ghumphir garne thau thaha chhaina re.",None,""),
 (481,'cm',"चन्दलाई किन ल्याउनुभएको, अनावश्यक।","Chand lai kina lyaunubhako, anaawashyak.",None,""),
 (484,'cm',"अब भाग ३ पनि हेर्न मन छ दाइ।","aba bhag 3 pani hernu man chha dai.",None,""),
 (498,'cm',"स्टुडियोको उज्यालो अँध्यारो छ।","studio ko ujyalo andhyaro chha.",None,"mild complaint; neutral label should be checked"),
]

# Manual review reasons for groups reviewed but NOT drafted (code, explanation)
R = {
 26:("INCOMPLETE","Opponent name is missing ('संगको सेमिफाइनल'); sentence is incomplete"),
 47:("SOURCE_TYPO","Name spelled two ways (सुवेदी / सुवदी); two-sentence text, check before drafting"),
 60:("LABEL","Self-statement labelled positive; sentiment unclear"),
 75:("AMBIG","Meaning of 'linu paryo' (take/hire/invite?) is unclear"),
 78:("LABEL","Rhetorical/sarcastic question labelled negative; sarcasm risk"),
 79:("TOXIC_LONG","Long, aggressive, partially unclear"),
 82:("AMBIG","'Mah chocolate ni khanna' is unclear and labelled positive"),
 83:("NO_CM_SWITCH","No natural English switch point without adding content"),
 85:("AMBIG","Implicit object (match?) - cannot draft without adding words"),
 86:("LABEL","Complaint about heat labelled positive"),
 91:("AMBIG","Elephant/symbol idiom; unclear meaning"),
 92:("AMBIG","Unclear meaning ('messi khai?')"),
 93:("AMBIG","Fragment with unclear referent"),
 98:("LABEL","Factual remark ('1 month old vlog') labelled negative"),
 104:("AMBIG","Unclear who 'sala' refers to; possible abuse"),
 110:("TOXIC","Profanity/slur; excluded from drafting"),
 111:("LABEL","Advice-like sentence labelled negative"),
 113:("TOXIC","Insult/slur"),
 114:("AMBIG","'Aarkako aasu lagxa' unclear; negative label unverified"),
 116:("AMBIG","'ride' (vlog? video?) unclear"),
 117:("LABEL","Complaint tone labelled neutral"),
 122:("AMBIG","Unclear meaning"),
 123:("NO_CM_SWITCH","Only loanword 'vlog'; no natural English switch available"),
 125:("AMBIG","Meaning unclear"),
 127:("LABEL","Emotional (tears) labelled neutral"),
 129:("FRAGMENT","Two-word fragment, label positive unverified"),
 131:("AMBIG","Slang unclear ('wakka dikka')"),
 132:("AMBIG","Slang/context-dependent political comment"),
 133:("AMBIG","'pls kindly call' - phone call or invitation? unclear"),
 135:("LABEL","Emotional/sad statement labelled neutral"),
 136:("TOXIC","Profanity"),
 138:("TOXIC","Abusive/political insult"),
 139:("TOXIC","Abusive"),
 143:("LABEL","Positive wish labelled neutral"),
 144:("AMBIG","Unclear meaning"),
 145:("AMBIG","Unclear meaning ('here paxi')"),
 152:("TOXIC","Profane/insulting"),
 153:("AMBIG","'dd baini' unclear (didi baini?)"),
 156:("LABEL","Statement of fact labelled negative"),
 157:("AMBIG","Ungrammatical, unclear"),
 158:("FRAGMENT","Headline-like fragment"),
 160:("TOXIC","Slur"),
 167:("ENG_ONLY","Almost entirely English"),
 169:("ENG_ONLY","Almost entirely English"),
 172:("LABEL","Sad/emotional statement labelled neutral"),
 174:("AMBIG","Unclear ('ka ho')"),
 178:("ENG_ONLY","English-only source"),
 179:("ENG_ONLY","English-only source"),
 181:("ENG_ONLY","English-only source"),
 188:("LABEL","Likely insult labelled neutral"),
 194:("AMBIG","Unclear meaning"),
 195:("AMBIG","Unclear meaning"),
 203:("LABEL","Contains hostility ('we hate ...') labelled neutral"),
 216:("LABEL","Accusatory comment labelled neutral"),
 226:("AMBIG","'kasto khell ho!' may be praise or complaint"),
 228:("ENG_ONLY","English-only source"),
 231:("ENG_ONLY","English-only source"),
 232:("AMBIG","'young' comparison unclear"),
 259:("TOXIC","Violent wish"),
 271:("LABEL","Criticism plus endorsement labelled neutral"),
 272:("AMBIG","Names/words unclear (samuxa nanu)"),
 277:("TOXIC","Profanity"),
 293:("LABEL","Expresses sadness but labelled neutral"),
 313:("ENG_ONLY","English-only source"),
 322:("NO_NATURAL_NEPALI","No natural Nepali equivalent of 'unsubscribe' without changing register"),
 323:("LABEL","Funny/amused remark labelled neutral"),
 332:("LABEL","Sad one-sided love labelled neutral"),
 340:("LABEL","Opinion/criticism labelled neutral"),
 343:("LABEL","Stance/request labelled neutral"),
 367:("LABEL","Implicit criticism labelled neutral"),
 373:("SARCASM","Possibly sarcastic; positive label unverified"),
 383:("SARCASM","Sarcastic ('garip des lai ramroi vayo i am heppy') labelled negative - sarcasm needs human check"),
 406:("ENG_ONLY","English-only source"),
 428:("TOXIC","Insult toward a person"),
 458:("DUPLICATE","Near-duplicate of the source in another group (La teso vaye euta geet gaunus)"),
}

def build(df):
    gids = list(dict.fromkeys(df.group_id))
    rows = []
    for idx,src,dev,rom,cm,note in D:
        rows.append(dict(group_id=gids[idx], src=src, devanagari_text=dev, romanized_text=rom,
                         code_mixed_text=cm, draft_note=note, generated_by="unverified draft"))
    pd.DataFrame(rows).to_csv('drafts.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([dict(group_id=gids[i], reason_code=c, reason=t) for i,(c,t) in R.items()]
                 ).to_csv('manual_review_reasons.csv', index=False, encoding='utf-8-sig')
    print(len(D),'drafted groups;',len(R),'manually flagged groups')

if __name__ == '__main__':
    d = pd.read_csv('/mnt/user-data/uploads/cross_script_source.csv', dtype=str,
                    keep_default_na=False, encoding='utf-8-sig')
    build(d)
