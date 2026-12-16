"""Execute facet requests against scoped assertions, never infer missing facts."""
from collections import defaultdict
import re

from tools.answers.presentation.answer_errors import clarification_result
from tools.answers.verification.context_policy import normalized
from tools.answers.planning.question_intent import FACET_LABELS
from tools.answers.evidence.content_selection import facets_for, unit_score
from tools.knowledge.evidence import claim_eligible


WORK_IN = {'diploma_thesis':'vo svojej diplomovej práci','diploma_project':'vo svojom diplomovom projekte',
           'bachelor_thesis':'vo svojej bakalárskej práci','bachelor_project':'vo svojom bakalárskom projekte'}
NOT_TOOLS = {'zpwiki','zp wiki','kemt','tuke','fei','hpc','lr','sk','hf','eval','loss','dp','bp','ok'}
TOOL_NOUNS = {'server','model','modely','modelu','dataset','datasety','databaza','databazy','framework','kniznica',
              'collection','api','agent','bot','chatbot','kontajner','sluzba','rozhranie','tools','tool'}


def _tool_concept(concept):
    """A tool or method name, not an access note or a URL."""
    from tools.answers.evidence.content_selection import named_tools
    if re.search(r'https?:|/|\.[a-z]{2,4}\b',concept) or len(concept.split())>4:return False
    tools={normalized(t) for t in named_tools(concept)}-NOT_TOOLS
    words=[w for w in normalized(concept).split()]
    return bool(tools) and all(w in tools or w in TOOL_NOUNS or any(w in normalized(t).split() for t in tools)
                               for w in words)
METHOD_PHRASE = re.compile(r'(?i)\b(?:vektorov\w*\s+a\s+textov\w*|vektorov\w*|textov\w*|sémantick\w*|full-?text\w*)\s+vyhľadáv\w*'
                           r'|\b(?:dotrénovani\w*|fine-?tuning\w*|znalostn\w* graf\w*|grafov\w* databáz\w*)')


READING = re.compile(r'\b(?:prestudova\w*|precita\w*|nastudova\w*|studuj\w*|zistite|zistit|oboznam\w*|pozrite|pozriet)\b')


def methods_sentence(person, label, rows, candidates):
    """One sentence with the tools and methods the cited records name."""
    from tools.answers.evidence.content_selection import named_tools
    found=[];starting=set();used=set();going=set()
    for row in candidates:
        text=re.sub(r'https?://\S+','',re.sub(r'^\s*(?:[-*+]\s+|\d+[.)]\s+)','',row['text']))
        # Reading about a method is not using it.
        if READING.search(normalized(text)):continue
        begins=bool(re.search(r'\b(?:zacin\w*|zacal\w*|skusa\w*|vyskusa\w*|testuj\w*)\b',normalized(text)))
        before=len(found)
        for phrase in METHOD_PHRASE.findall(text):found.append(phrase.strip())
        for concept in row.get('concepts') or []:
            if isinstance(concept,str) and (_tool_concept(concept) or METHOD_PHRASE.fullmatch(concept.strip())):
                found.append(concept.strip())
        found+=[t for t in named_tools(text) if not re.search(r'\.[a-z]{2,4}$|/',t) and normalized(t) not in NOT_TOOLS
                and (len(t)>=3 or t.lower() in NOT_TOOLS)]
        if begins:starting|={normalized(t) for t in found[before:]}  # "začíname pracovať na GraphRAG" is no use yet
        if row.get('phase') not in {'planned','assignment'}:
            used|={normalized(t) for t in found[before:]}
            if not begins:going|={normalized(t) for t in found[before:]}  # used past the start in another record
    tools=[]
    for name in found:
        key=normalized(name)
        if not key or key in NOT_TOOLS or any(f' {key} ' in f' {normalized(t)} ' for t in tools):continue
        tools=[t for t in tools if f' {normalized(t)} ' not in f' {key} ']  # "MCP" inside "MCP server"
        tools.append(name)
    if not tools:return None
    topic=next((re.sub(r'^\s*(?:Téma|Názov)\s*:\s*','',r['text']).strip() for r in rows if r['kind']=='topic'
                and not r['text'].strip().endswith(':') and not r['text'].lstrip().startswith('#')),None)
    kind=next((r.get('work_type') for r in rows if r.get('work_type')),None)
    where=WORK_IN.get(kind,'vo svojej práci')+' ('+label.split()[-1]+')' if not topic else WORK_IN.get(kind,'vo svojej práci')+' „'+topic+'“'
    # A tool named only in the assignment or a task is to be used, not yet used.
    tools=[t+(' (začína)' if normalized(t) in starting-going else ' (v zadaní)' if normalized(t) not in used else '')
           for t in tools]
    return person+' '+where+' podľa záznamov využíva: '+', '.join(tools)+'.'


def answer_facets(bound, index, units, *, engine, limit):
    plan=bound.spec
    people=[p for p in plan.people if p.role=='student']
    base={'engine':engine,'index_version':index['index_version'],'knowledge_version':index['version'],
          'accepted_for_delivery':True,'claims':[],'complete':False,'truncated':False,'truncation_reasons':[],
          'name_resolution':bound.resolution}
    def clarify(reason,text):
        return {**base,**clarification_result(text,reason,engine=engine,index_version=index['index_version'])}
    if not people:return clarify('missing_subject','Uveď celé meno študenta, ktorého práce mám prehľadať.')
    paths={p.source_document for p in people if p.source_document}
    groups=defaultdict(list)
    for row in units:
        if not claim_eligible(row) or row['person'] not in {p.name for p in people}:continue
        if paths and row['source_path'] not in paths:continue
        if not row.get('work_label') or not plan.matches_work(row['person'],row['work_label'],row.get('work_type'),row.get('work_year')):continue
        period=plan.period
        if period and period.field!='work_year':
            actual=row.get(period.field)
            if not actual or not period.start<=actual<=period.end:continue
        groups[(row['person'],row['work_label'])].append(row)
    from tools.answers.planning.question_plan import ambiguous_work_choice
    message=ambiguous_work_choice(plan,[{'person':p,'work_label':label} for p,label in groups])
    if message:return clarify('ambiguous_work',message)
    for person in people:
        labels=[label for name,label in groups if name==person.name]
        if plan.scope=='selected_works':
            from tools.retrieval.work_selector import label_key
            for work in plan.works:
                if work.person in {None,person.name} and any(v not in {label_key(label) for label in labels} for v in work.labels):
                    return clarify('unresolved_work_selection','Niektoré požadované práce osoby '+person.name+' sa v indexe nenašli. Uveď presné označenia prác.')
    order={p.name:i for i,p in enumerate(people)}
    keys=sorted(groups,key=lambda k:(order[k[0]],-(max(r.get('work_year') or 0 for r in groups[k])),k[1]))
    if len(people)>1:
        by_person={p.name:[key for key in keys if key[0]==p.name] for p in people}
        keys=[part[i] for i in range(max((len(v) for v in by_person.values()),default=0))
              for part in by_person.values() if i<len(part)]
    requested=plan.facets or ['assignment','results']
    from tools.answers.planning.question_intent import requested_facets
    personal_facets={p.name:(requested_facets(p.focus) or ['assignment','results']) if p.focus else requested for p in people}
    requested=list(dict.fromkeys(f for facets in personal_facets.values() for f in facets))
    # Proposed goals stay planned and are found under their literal goal heading.
    goal_headers={}
    tentative_goals=set()
    for row in units:
        if row.get('section_scope')=='work' and re.fullmatch(r'(?:mozne |predbezne )?ciele(?: semestralneho projektu)?',normalized(row['text'])):
            goal_headers.setdefault((row['person'],row.get('work_label')),[]).append(row['line'])
            if normalized(row['text']).startswith(('mozne ','predbezne ')):
                tentative_goals.add((row['person'],row.get('work_label')))
    lines=[];evidence=[];missing=False;truncated=len(keys)>limit;size=0;notes=[]
    cells=defaultdict(list)
    for key in keys[:limit]:
        person,label=key
        lines.append('**'+person+' — '+label+'**')
        used=set();work_size=0
        work_budget=18000//max(1,min(len(keys),limit))
        for facet in personal_facets[person]:
            candidates=[]
            for row in groups[key]:
                if row['kind'] in {'reference','work_record','meeting','supervisor','consultant','lifecycle','topic'}:continue
                role={'assignment':'assignment','planned':'task','result':'progress','progress':'progress'}.get(row['phase'],'other')
                proposal=(facet=='assignment' and row['phase']=='planned' and row.get('section_scope')=='work'
                    and any(n<row['line'] for n in goal_headers.get(key,[])))
                if re.fullmatch(r'(?:predbezne )?(?:zadanie|ciele)',normalized(row['text'])):continue
                if facet in facets_for(row['text'],role,plan.question,row['phase']) or proposal:candidates.append(row)
            if facet=='assignment' and not candidates:
                # A work without an assignment section still states its topic.
                candidates=[r for r in groups[key] if r['kind']=='topic' and not re.fullmatch(r'\s*#+\s.*',r['text'])
                            and not r['text'].strip().endswith(':')]
            if facet=='results' and not candidates:
                # The recorded state of a work without an explicit result.
                candidates=[r for r in groups[key] if r['phase'] in {'result','progress'}
                            and r['kind'] not in {'reference','work_record','meeting','supervisor','consultant','lifecycle','topic'}
                            and not re.fullmatch(r'(?:ostatne|dalsie) ulohy (?:su otvorene|neboli vyriesene)\.?',normalized(r['text']).strip('- '))]
            if facet=='methods' and re.search(r'\b(?:frontend\w*|backend\w*)\b',normalized(plan.question)):
                candidates=[r for r in candidates if re.search(r'\b(?:frontend\w*|backend\w*)\b',normalized(r['text']))
                    or 'databaz' in normalized(r['text']) and not re.search(r'\[[xX]\]',r['text'])]
            if facet=='results' and 'funkcnost' in normalized(plan.question):
                candidates=[r for r in candidates if re.search(r'\b(?:funguje|funguju|funkcn\w*)\b',normalized(r['text']))]
            from tools.knowledge.query import _terms
            question_terms=_terms(plan.question)
            def score(row):
                text_terms=_terms(row['text'])
                overlap=sum(any(a.startswith(b) or b.startswith(a) for a in text_terms) for b in question_terms)
                checklist=bool(re.match(r'\s*[-*]?\s*\[[xX]\]',row['text']))
                return unit_score(row['text'],{'result':'progress','progress':'progress','planned':'task'}.get(row['phase'],row['phase']),facet)+12*overlap-35*checklist
            candidates.sort(key=lambda r:(-score(r),r['line']))
            if facet=="assignment":candidates.sort(key=lambda r:r["line"])
            distinct={}
            for row in candidates:distinct.setdefault(normalized(row['text']),row)
            candidates=list(distinct.values())
            if facet=='methods' and personal_facets[person]==['methods'] and candidates and plan.presentation not in {'comparison','table'}:
                sentence=methods_sentence(person,label,groups[key],candidates)
                if sentence:
                    lines.append(sentence);cells[(key,facet)].append(sentence)
                    for row in candidates:
                        if row['id'] not in used:evidence.append(row);used.add(row['id'])
                    continue
            lines.append(FACET_LABELS[facet]+':')
            if not candidates:
                notice=person+' — '+label+': '+FACET_LABELS[facet].lower()+': v podkladoch chýbajú doložené údaje.'
                notes.append(notice);lines.append(notice);cells[(key,facet)].append(notice);missing=True;continue
            take=2 if plan.presentation=='brief' and facet!='assignment' else len(candidates)
            if len(candidates)>take:truncated=True
            for row in candidates[:take]:
                if size+len(row['text'])>18000 or work_size+len(row['text'])>work_budget:
                    truncated=True;continue
                size+=len(row['text']);work_size+=len(row['text'])
                quote=re.sub(r'^\s*(?:[-*+]\s+|\d+[.)]\s+)','',row['text'])
                phase={'assignment':'zadanie','planned':'plán','progress':'priebežný stav','result':'zaznamenaný výsledok'}.get(row['phase'],'podklad')
                if facet=='assignment' and row['phase']=='planned':phase='navrhovaný cieľ'
                if row['kind']=='topic':phase='téma alebo názov'
                if row.get('completion_basis')=='checked_task':phase='úloha označená ako splnená'
                lines.append('- '+quote+' ('+phase+')')
                cells[(key,facet)].append(quote+' ('+phase+')')
                if row['id'] not in used:evidence.append(row);used.add(row['id'])
            if facet=='assignment' and candidates and key in tentative_goals:
                note=person+' — '+label+': zdroj tieto body označuje ako možné/navrhované ciele, nie ako potvrdené splnené výsledky.'
                notes.append(note);lines.append(note)
            if not cells[(key,facet)]:lines.append('Doložené výňatky sa nezmestili do tohto výpisu.')
    if plan.presentation in {'comparison','table'} and keys:
        from tools.answers.presentation.presentation import comparison_table
        table=comparison_table(['Oblasť',*(name+' — '+label for name,label in keys[:limit])],
            [(FACET_LABELS[facet],['\n'.join(cells[(key,facet)]) for key in keys[:limit]]) for facet in requested])
        if table:lines=['\n'.join(table)]
        elif plan.presentation=='table':lines.append('Podklady sú príliš dlhé alebo obsahujú zložité citácie; prehľad uvádzam v samostatných sekciách.')
    if groups and not evidence and truncated:
        return clarify('content_budget_exceeded','Doložené podklady sa nezmestili do výpisu. Zúž otázku na jednu prácu alebo konkrétnu oblasť; nejde o potvrdenie, že údaje chýbajú.')
    if not groups:
        lines=['Pre požadované osoby a práce sa v dostupných podkladoch nenašli zodpovedajúce údaje.']
    for p in people:
        if not any(key[0]==p.name for key in groups):
            notes.append(p.name+': požadované podklady k práci sa nenašli.')
            lines.append(p.name+': požadované podklady k práci sa nenašli.');missing=True
        elif not any(key[0]==p.name for key in keys[:limit]):
            notes.append(p.name+': podklady sa nezmestili do limitu výpisu. Zvýš limit alebo zúž otázku.')
            lines.append(p.name+': podklady sa nezmestili do limitu výpisu. Zvýš limit alebo zúž otázku.');missing=True
    if any(c.kind=='current_status' for c in plan.conditions):
        note='Ide o zaznamenané podklady; samy nepotvrdzujú aktuálny stav k dnešnému dňu.'
        lines.append(note);notes.append(note)
    if truncated:
        note='Zobrazený je obmedzený výber. Zúž otázku na osobu, prácu, obdobie alebo konkrétnu oblasť.'
        lines.append(note);notes.append(note)
    urls=list(dict.fromkeys(r['source_url'] for r in evidence))
    if urls:lines.append('Zdroje: '+', '.join(urls))
    text='\n\n'.join([*bound.resolution.get('notices',[]),*lines])
    from tools.answers.verification.context_policy import citation_check,text_urls
    allowed=set(urls)
    for row in evidence:allowed|=text_urls(row['text'])
    if not citation_check({'answer':text,'source_urls':urls},allowed)['citations_ok']:
        from tools.knowledge.query import ContentAnswerRejected
        raise ContentAnswerRejected('Planned answer citations rejected')
    return {**base,'status':'ok' if evidence else 'no_answer','reason':None if evidence else 'missing_evidence',
        'answer':text,'source_urls':urls,'evidence':evidence,'truncated':truncated,'presentation_notes':notes,
        'truncation_reasons':['content_result_limit'] if truncated else [],
        'answer_coverage':{'scope':'assignment' if requested==['assignment'] else 'overview',
            'status':'partial' if missing or truncated else 'supported' if evidence else 'not_found','warnings':[],
            'limitations':['content_result_limit'] if truncated else []}}
