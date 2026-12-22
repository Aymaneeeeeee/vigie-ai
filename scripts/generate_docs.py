"""Generate an editable 14-slide deck and a report from preserved results."""
from pathlib import Path
import json
import re
import sys
from xml.sax.saxutils import escape
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import ROOT,RESULTS,read_json
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,KeepTogether
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DOCS=ROOT/'docs'
summary=read_json(RESULTS/'bilan.json');other=read_json(RESULTS/'comparaison.json')
a=summary['equilibre'];b=other['equilibre']

slides=[
('VIGIE AI','Détection précoce de fumée en vidéo',[
 'Classification temporelle · scènes fixes · données FIgLib',
 'Du modèle scientifique à une application web vérifiable',
 'Démonstration académique, sans usage opérationnel de sécurité'],
 'Je présente Vigie AI, un projet de Computer Vision consacré à la détection de fumée dans des séquences de caméra fixe. Le livrable associe les expérimentations fournies à une application permettant de vérifier les scores, les erreurs et les explications visuelles. Je distingue tout au long de cet exposé les résultats précalculés et les nouvelles inférences. Les performances disponibles sont limitées : je les présenterai telles qu’elles sont, sans les transformer en promesse de surveillance opérationnelle.'),
('01 / QUESTION SCIENTIFIQUE','Détecter une évolution, pas un rectangle',[
 'Entrée : séquence vidéo d’une scène fixe',
 'Sortie : score temporel et première alerte confirmée',
 'Pas de boîte englobante ni de localisation d’un foyer',
 'Les flammes isolées ne sont pas spécifiquement évaluées'],
 'Le signal étudié est un panache qui devient visible au cours du temps. Une seule image peut être ambiguë, notamment avec les nuages ou les changements d’éclairage. L’objectif est donc de classer un événement vidéo en tenant compte de son évolution. La sortie ne représente pas un objet localisé : aucune boîte englobante n’est produite. Le titre incendie ne doit pas laisser croire à une validation spécifique des flammes isolées, absente du corpus évalué ici.'),
('02 / CORPUS','164 extraits, 82 dates',[
 'FIgLib / HPWREN : deux extraits de 20 vues par date',
 'Apprentissage : 44 dates / 88 extraits',
 'Validation : 17 dates / 34 extraits',
 'Test : 21 dates / 42 extraits, classes équilibrées',
 'Les extraits d’une date restent dans une seule division'],
 'Le manifeste définit précisément les séquences retenues. Pour chaque date, le projet utilise un extrait négatif avant l’événement et un extrait positif autour de la première apparition annotée. Le regroupement par date évite qu’une paire d’extraits très liée se retrouve à la fois en apprentissage et en test. Cela ne garantit toutefois pas une séparation géographique : certains sites peuvent revenir à des dates différentes. Le nombre de séquences de test reste petit, et l’équilibre des classes diffère d’une surveillance réelle.'),
('03 / ARCHITECTURE','EfficientNet-B0 + LSTM',[
 'RGB 384×216 → interpolation 160×288 → normalisation ImageNet',
 'EfficientNet-B0 gelé, poids ImageNet V1',
 'Référence fixe : moyenne des trois premières vues',
 '1 280 descripteurs + 8 statistiques → projection 24 + 8',
 'Fenêtre de 4 vues → LSTM 20 unités → logit → sigmoid'],
 'Je réutilise l’architecture exacte du projet. Le backbone gelé produit des activations, auxquelles on soustrait une référence de scène obtenue sur les trois premières observations. Les différences sont résumées par des descripteurs profonds et des statistiques spatiales. Une projection compacte puis un LSTM traitent quatre observations postérieures à la référence. L’application importe directement ce code et charge les poids existants ; aucune phase d’apprentissage ne se produit au lancement.'),
('04 / DÉCISION','Deux observations pour confirmer',[
 'Référence : trois vues initiales sans fumée',
 'Premier score à l’indice 6 ; confirmation au plus tôt à l’indice 7',
 'Alerte si deux scores consécutifs sont ≥ au seuil',
 'Score extrait = maximum des minima des paires successives',
 'À 60 s/vue : première confirmation ≈ 7 min depuis le début'],
 'La règle de persistance évite de confirmer un pic isolé. Elle impose de disposer de deux scores successifs au-dessus du seuil. Trois observations initialisent la référence, puis quatre permettent la première sortie ; une huitième observation permet la première confirmation. À une observation par minute, il faut donc environ sept minutes depuis le début. Cette chronologie doit être distinguée du délai calculé depuis l’apparition annotée, dont je parlerai dans les résultats.'),
('05 / TRAÇABILITÉ','Ce que l’archive permet d’affirmer',[
 '41 fichiers scientifiques inchangés, vérifiés par SHA-256',
 'Poids LSTM présents ; seuil équilibré 0,21',
 'Régression logistique : scores présents, poids absents ; seuil 0,46',
 'Notebook fourni : 15 cellules de code, aucune sortie sauvegardée',
 'Les résultats GPU finaux annoncés ne sont pas disponibles'],
 'L’audit impose une distinction essentielle. Le dossier reçu provient de Projet_Vigie.zip, et non de l’archive T4 mentionnée dans la demande. Le notebook ne contient pas les sorties d’une exécution finale. Je ne peux donc pas attribuer les tableaux à un entraînement GPU final. Les poids LSTM permettent une véritable nouvelle inférence. Pour la seconde méthode, seuls les scores sont disponibles : l’application les compare mais ne prétend pas disposer d’un modèle sérialisé absent.'),
('06 / RÉSULTATS','LSTM : rappel élevé, fausses alertes nombreuses',[
 f"Seuil validé : {a['seuil']:.2f} · TP {a['VP']} / FP {a['FP']} / FN {a['FN']} / TN {a['VN']}",
 f"Précision : {a['precision']:.2%} · Rappel : {a['rappel']:.2%}",
 f"Accuracy : {a['exactitude']:.2%} · F1 : {a['f1']:.3f}",
 f"AUC : {summary['auc']:.4f} · AP : {summary['ap']:.4f}",
 'Délai médian TP : 60 s depuis l’apparition annotée'],
 'Au seuil équilibré, le LSTM retrouve quinze événements positifs sur vingt et un, mais déclenche aussi quatorze fausses alertes parmi les vingt et un négatifs. La précision se situe autour de cinquante-deux pour cent et l’AUC est proche de zéro virgule cinq. Ces résultats ne démontrent pas une séparation robuste des classes. Le délai médian de soixante secondes concerne seulement les événements retrouvés, depuis l’apparition annotée qui est alignée dans les extraits positifs. Il ne correspond pas à une analyse complète démarrant en une minute.'),
('07 / COMPARAISON','La méthode locale privilégie le rappel',[
 'Statistiques de changement + StandardScaler + LogisticRegression',
 f"Seuil {b['seuil']:.2f} · TP {b['VP']} / FP {b['FP']} / FN {b['FN']} / TN {b['VN']}",
 f"Précision {b['precision']:.2%} · Rappel {b['rappel']:.2%} · F1 {b['f1']:.3f}",
 f"AUC {other['auc']:.4f} · AP {other['ap']:.4f}",
 'Comparaison exploratoire après consultation du premier test'],
 'La régression logistique exploite des changements locaux de luminosité, texture et désaturation. Elle retrouve davantage de positifs au seuil choisi, mais classe presque tous les négatifs comme alertes. Le gain de rappel doit donc être interprété avec les faux positifs, et non seul. Cette comparaison a été conduite après examen du premier test ; elle reste exploratoire. Dans l’application, un seuil commun sert à explorer le compromis sur les mêmes scores, tout en rappelant les seuils validés propres à chaque méthode.'),
('08 / ERREURS','Les confusions font partie du résultat',[
 'VP, VN, FP et FN : quatre séquences réelles fournies',
 'Contextes négatifs : nuages, horizon voilé, nuit, éblouissement…',
 'Matrice de confusion, ROC, précision-rappel et liste des erreurs',
 'Le curseur explore le test ; il ne valide pas un nouveau seuil'],
 'Une démonstration scientifique ne doit pas sélectionner uniquement un exemple réussi. Les quatre types de décision sont donc accessibles. Le jury peut observer les images, lire les scores et déplacer le seuil pour voir comment la décision change. Les contextes réels sont présentés pour analyser les confusions, mais ne sont pas utilisés comme entrées du modèle. Explorer ce test ne doit pas être confondu avec une nouvelle validation ou une estimation indépendante des performances.'),
('09 / EXPLICABILITÉ','Grad-CAM : une contribution, pas une preuve',[
 'Gradient du logit courant sur les activations convolutives',
 'Historique et référence fixes ; contribution positive affichée',
 'Image originale et superposition calculées réellement',
 'Aucune segmentation ni garantie de causalité physique',
 'Méthode applicable ici au LSTM, pas à la régression locale'],
 'Grad-CAM permet d’inspecter les régions qui contribuent positivement au logit courant. La référence et la fenêtre temporelle sont maintenues fixes ; le gradient est calculé par rapport aux activations. Une carte chaude peut mettre en évidence une région pertinente ou un raccourci visuel du modèle. Ce n’est ni une segmentation ni une preuve que la fumée est effectivement présente. Je présente séparément les planches enregistrées à l’origine et les cartes nouvellement calculées.'),
('10 / APPLICATION','Une chaîne complète, exécutée localement',[
 'React / TypeScript / Vite / Tailwind / Recharts / Lucide',
 'FastAPI → FFmpeg / OpenCV → PyTorch → SQLite',
 'Inférence en tâche de fond et progression dans l’interface',
 'GPU si disponible avec PyTorch CUDA ; essais validés sur CPU',
 'Mode hors ligne après installation et mise en cache des poids'],
 'L’application sépare la présentation de l’inférence. Le navigateur importe une vidéo et affiche sa progression ; le backend décode les observations, charge les poids et applique la même règle temporelle que l’expérience. Les analyses sont stockées localement dans SQLite et peuvent être consultées ou supprimées. Les ressources graphiques ne dépendent pas d’un CDN. Après l’installation initiale et la mise en cache des poids ImageNet, la démonstration fonctionne hors ligne.'),
('11 / DÉMONSTRATION','Un parcours vérifiable devant le jury',[
 '1. Ouvrir le dashboard et rappeler la provenance des métriques',
 '2. Lire VP puis FP/FN ; modifier le seuil',
 '3. Comparer les deux méthodes sur les scores enregistrés',
 '4. Importer une vidéo, lancer le LSTM et générer Grad-CAM',
 '5. Consulter l’historique et identifier un essai hors distribution'],
 'Je commence par les archives réelles afin de rendre la démonstration indépendante du réseau et de la durée d’acquisition. Je montre un vrai positif, puis un échec, avant de modifier le seuil. Je passe ensuite à une nouvelle inférence et à une carte Grad-CAM. Si j’utilise la vidéo accélérée préparée pour l’essai d’intégration, je précise explicitement que son pas court est hors distribution : elle prouve le fonctionnement de la chaîne logicielle, pas une nouvelle performance scientifique.'),
('12 / VALIDATION ET LIMITES','Vérifier le logiciel, respecter les limites du modèle',[
 '9 tests API/unitaires, 5 tests scientifiques, 3 tests frontend',
 'Parcours navigateur complet : import → inférence → XAI → suppression',
 'Quatre séquences : écart CPU aux scores d’origine < 0,000020',
 'Caméra USB implémentée, matériel non validé ; GPU non testé',
 'Perturbations synthétiques séparées des scènes réelles'],
 'Les tests reproduisent les bilans enregistrés et vérifient la règle de confirmation, les erreurs de l’API, le chargement du modèle et Grad-CAM. Le parcours navigateur utilise réellement le backend et le LSTM. L’écart numérique sur les quatre séquences fournies reste très faible. Ces vérifications ne prouvent pas la généralisation du détecteur. L’acquisition caméra reste à vérifier sur du matériel physique ; les tests de robustesse synthétiques ne remplacent pas une évaluation terrain.'),
('13 / PERSPECTIVES','Une base expérimentale transparente',[
 'Préserver les artefacts, rendre chaque décision inspectable',
 'Évaluer des négatifs en surveillance continue et les alertes/heure',
 'Séparer géographiquement les sites et utiliser un test indépendant',
 'Étudier calibration, dérive et adaptation de la référence',
 'FIgLib / HPWREN · UC San Diego · CC BY-NC 4.0'],
 'Le livrable aboutit à une application fonctionnelle qui conserve les résultats existants et rend leurs limites visibles. La prochaine étape scientifique serait un protocole indépendant avec des négatifs de surveillance continue, une séparation géographique et une mesure des fausses alertes par heure. Il faudrait également étudier la calibration et les changements de scène avant d’envisager un usage opérationnel. Les données proviennent de FIgLib et HPWREN, avec les restrictions d’usage rappelées dans le rapport. Je peux maintenant répondre à vos questions et parcourir les exemples avec vous.')
]

talk=['# Script oral de soutenance','', 'Durée indicative : 10 à 12 minutes avec une démonstration de 2 à 3 minutes. Les durées restent à adapter au rythme de parole.','']
for i,(_,title,_,notes) in enumerate(slides,1):
    talk.extend([f'## Diapositive {i} — {title}','',notes,''])
(DOCS/'script_oral.md').write_text('\n'.join(talk),encoding='utf-8')

# Clean comparison chart based only on recorded summaries.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig,ax=plt.subplots(figsize=(9,4),facecolor='#101e21');ax.set_facecolor('#101e21')
x=np.arange(4);width=.32
ax.bar(x-width/2,[a[k] for k in ['exactitude','precision','rappel','f1']],width,label='EfficientNet-B0 + LSTM',color='#8ee9b6')
ax.bar(x+width/2,[b[k] for k in ['exactitude','precision','rappel','f1']],width,label='Changements locaux + RL',color='#efb77b')
ax.set_xticks(x,['Accuracy','Précision','Rappel','F1']);ax.set_ylim(0,1);ax.tick_params(colors='#c8dcd3');ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#486057');ax.grid(axis='y',alpha=.12,color='white');ax.set_axisbelow(True)
legend=ax.legend(loc='upper left',frameon=False,labelcolor='#c8dcd3',fontsize=9)
fig.tight_layout();fig.savefig(DOCS/'comparaison-modeles.png',dpi=180);plt.close(fig)

prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
bg='0B1518';ink='E4F0E9';mint='91E8B7';muted='9CB3AA'
def text(slide,x,y,w,h,content,size=20,color=ink,bold=False):
    box=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=box.text_frame;tf.word_wrap=True
    for i,line in enumerate(content.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color);p.space_after=Pt(14)
    return box
for i,(label,title,bullets,notes) in enumerate(slides):
    slide=prs.slides.add_slide(prs.slide_layouts[6]);slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor.from_string(bg)
    text(slide,.65,.42,11,.4,'VIGIE AI    /    '+label,11,mint,True)
    text(slide,.65,1.08,12,1,title,33,ink,True)
    has_image=i in [0,2,6,7,8,9,10,11]
    text(slide,.7,2.45,6.1 if has_image else 11.8,4.25,'\n'.join('• '+t for t in bullets),19 if has_image else 23,ink)
    if has_image:
        path=DOCS/'comparaison-modeles.png' if i in [6,7] else RESULTS/('FP.jpg' if i in [8,9] else 'VP.jpg')
        if i in [10,11] and (DOCS/'dashboard.png').exists():
            # Crop dashboard to first screen, preserving readability on slide.
            from PIL import Image as PILImage
            image=PILImage.open(DOCS/'dashboard.png');image.crop((250,70,1440,820)).save(DOCS/'dashboard-slide.png')
            path=DOCS/'dashboard-slide.png'
        pic=slide.shapes.add_picture(str(path),Inches(7.25),Inches(2.65),width=Inches(5.4))
        if pic.height>Inches(3.7):
            ratio=Inches(3.7)/pic.height;pic.width=int(pic.width*ratio);pic.height=Inches(3.7)
        caption='Résultats précalculés fournis' if i in [6,7,8,9] else 'Application et images réelles FIgLib / HPWREN'
        text(slide,7.25,6.15,5.4,.45,caption,10,muted)
    text(slide,.65,7.03,11,.25,'FIgLib / HPWREN · UC San Diego · CC BY-NC 4.0   |   Prototype académique, sans usage de sécurité',9,muted)
    text(slide,12.0,6.96,.7,.4,f'{i+1:02d} / 14',10,mint)
    slide.notes_slide.notes_text_frame.text=notes
prs.save(DOCS/'Soutenance_VIGIE_AI.pptx')

# Report: Unicode font and tables, generated from the reviewable Markdown source.
font_candidates=[Path('C:/Windows/Fonts/arial.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
font=next((f for f in font_candidates if f.exists()),None)
if font:pdfmetrics.registerFont(TTFont('Vigie',str(font)))
font_name='Vigie' if font else 'Helvetica'
styles=getSampleStyleSheet()
styles.add(ParagraphStyle('BodyFR',fontName=font_name,fontSize=10,leading=15,spaceAfter=10,textColor=colors.HexColor('#22362f')))
styles.add(ParagraphStyle('TitleFR',fontName=font_name,fontSize=22,leading=28,spaceAfter=20,textColor=colors.HexColor('#173f2e')))
styles.add(ParagraphStyle('SectionFR',fontName=font_name,fontSize=14,leading=20,spaceBefore=13,spaceAfter=10,textColor=colors.HexColor('#176044')))
styles.add(ParagraphStyle('CellFR',fontName=font_name,fontSize=8,leading=11,spaceAfter=0))
content=(DOCS/'rapport.md').read_text(encoding='utf-8').splitlines()
story=[];table_rows=[]
def flush_table():
    if not table_rows:return
    data=[[Paragraph(escape(c),styles['CellFR']) for c in row] for row in table_rows]
    table=Table(data,colWidths=[183,120,172],repeatRows=1,hAlign='LEFT')
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#d9ecdf')),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#bfd3c7')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
    story.extend([table,Spacer(1,14)]);table_rows.clear()
for line in content:
    if line.startswith('|'):
        cells=[c.strip() for c in line.strip('|').split('|')]
        if not all(re.fullmatch(r'[:\- ]+',c) for c in cells):table_rows.append(cells)
        continue
    flush_table()
    if line.startswith('# '):story.append(Paragraph(escape(line[2:]),styles['TitleFR']))
    elif line.startswith('## '):story.append(Paragraph(escape(line[3:]),styles['SectionFR']))
    elif line.strip():story.append(Paragraph(escape(line),styles['BodyFR']))
flush_table()
story.extend([Paragraph('Interface de démonstration',styles['SectionFR'])])
if (DOCS/'dashboard-slide.png').exists():story.append(Image(str(DOCS/'dashboard-slide.png'),width=475,height=299))
story.append(Paragraph('Comparaison aux seuils équilibrés validés',styles['SectionFR']))
story.append(Image(str(DOCS/'comparaison-modeles.png'),width=475,height=211))
def page_footer(canvas,doc):
    canvas.setFont(font_name,8);canvas.setFillColor(colors.HexColor('#527363'));canvas.drawString(48,27,'VIGIE AI · Complément au rapport original · Résultats fournis, sans entraînement supplémentaire');canvas.drawRightString(547,27,str(doc.page))
SimpleDocTemplate(str(DOCS/'Rapport_VIGIE_AI.pdf'),pagesize=(595,842),rightMargin=48,leftMargin=48,topMargin=43,bottomMargin=47,title='VIGIE AI — Rapport scientifique et intégration',author='Vigie Research').build(story,onFirstPage=page_footer,onLaterPages=page_footer)
print('Generated report PDF, 14 editable slides with speaker notes, oral script and comparison figure.')
