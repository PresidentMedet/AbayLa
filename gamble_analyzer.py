"""
GambleGuard — Гибридный ИИ анализатор
ML (Gradient Boosting) + Groq LLM (llama-3.3-70b)
"""
import os, math, json
import numpy as np

try:
    import joblib
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

ML_DIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ml')
MODEL_PATH   = os.path.join(ML_DIR, 'gamble_model.pkl')
SCALER_PATH  = os.path.join(ML_DIR, 'gamble_scaler.pkl')
DATASET_PATH = os.path.join(ML_DIR, 'training_data.json')
os.makedirs(ML_DIR, exist_ok=True)

RISK_LABELS = {0:'Норма', 1:'Зона риска', 2:'Средний риск', 3:'Высокий риск'}
FEATURE_NAMES = [
    'impulsivity','loss_chasing','bet_escalation','loss_denial',
    'max_bet_ratio','bet_variance','game_acceleration','loss_rate',
    'hr_stress','hrv_low','hr_peak',
    'cam_anxiety','cam_excitement','cam_depression','cam_combined',
]
FEATURE_RU = {
    'impulsivity':'Импульсивность','loss_chasing':'Погоня за проигрышем',
    'bet_escalation':'Эскалация ставок','loss_denial':'Игнорирование потерь',
    'max_bet_ratio':'Макс. ставка/баланс','bet_variance':'Хаотичность ставок',
    'game_acceleration':'Ускорение игры','loss_rate':'Частота проигрышей',
    'hr_stress':'Стресс пульса','hrv_low':'Низкий HRV','hr_peak':'Пик возбуждения',
    'cam_anxiety':'Тревога (камера)','cam_excitement':'Возбуждение (камера)',
    'cam_depression':'Подавленность (камера)','cam_combined':'Тревога+возбуждение',
}

def extract_features(game_data, heart_data, emotion_data):
    bets     = game_data.get('bets', [100])
    outcomes = game_data.get('outcomes', [0])
    raw_dts  = game_data.get('decision_times', [3000])
    bal0     = game_data.get('initial_balance', 1000)
    hr       = heart_data.get('readings', [72])
    hr_base  = heart_data.get('baseline', 72)
    f = {}

    # Timestamps → дельты + ограничение [200, 15000]мс
    if raw_dts and len(raw_dts) > 1 and raw_dts[0] > 1_000_000:
        dts = [raw_dts[i]-raw_dts[i-1] for i in range(1, len(raw_dts))]
    else:
        dts = list(raw_dts)
    dts = [max(200, min(15000, d)) for d in dts]

    avg_dt = sum(dts)/len(dts) if dts else 3000
    f['impulsivity'] = round(max(0.0, min(1.0, (3000-avg_dt)/2500)), 3)

    chases = losses = 0
    for i in range(1, len(bets)):
        if i-1 < len(outcomes) and outcomes[i-1] < 0:
            losses += 1
            if bets[i] > bets[i-1]: chases += 1
    f['loss_chasing'] = round(chases/max(losses,1), 3) if losses else 0.0

    if len(bets) >= 4:
        h = len(bets)//2
        early = sum(bets[:h])/h; late = sum(bets[h:])/(len(bets)-h)
        f['bet_escalation'] = round(max(0.0, min(1.0, (late-early)/max(early,1))), 3)
    else:
        f['bet_escalation'] = 0.0

    total_loss = max(0, -sum(outcomes)) if outcomes else 0
    f['loss_denial']   = round(min(1.0, (total_loss/max(bal0,1))*1.5), 3)
    f['max_bet_ratio'] = round(min(1.0, (max(bets) if bets else 0)/max(bal0,1)*1.5), 3)

    if len(bets) > 1:
        mb  = sum(bets)/len(bets)
        std = math.sqrt(sum((b-mb)**2 for b in bets)/len(bets))
        f['bet_variance'] = round(min(1.0, std/max(mb,1)), 3)
    else:
        f['bet_variance'] = 0.0

    if len(dts) >= 4:
        h = len(dts)//2
        a1 = sum(dts[:h])/h; a2 = sum(dts[h:])/(len(dts)-h)
        f['game_acceleration'] = round(max(0.0, min(1.0, (a1-a2)/max(a1,1))), 3)
    else:
        f['game_acceleration'] = 0.0

    f['loss_rate'] = round(sum(1 for o in outcomes if o<0)/max(len(outcomes),1), 3)

    if hr and len(hr) > 2:
        f['hr_stress'] = round(max(0.0, min(1.0, ((sum(hr)/len(hr))-hr_base)/max(hr_base,1)*4)), 3)
    else:
        f['hr_stress'] = 0.1

    if hr and len(hr) > 3:
        diffs = [abs(hr[i]-hr[i-1]) for i in range(1,len(hr))]
        f['hrv_low'] = round(max(0.0, min(1.0, 1-(sum(diffs)/len(diffs))/20)), 3)
    else:
        f['hrv_low'] = 0.2

    f['hr_peak']        = round(max(0.0, min(1.0, (max(hr)-hr_base)/max(hr_base,1)*3)), 3) if hr else 0.1
    f['cam_anxiety']    = round(min(1.0, emotion_data.get('anxiety',20)/100), 3)
    f['cam_excitement'] = round(min(1.0, emotion_data.get('excite',20)/100), 3)
    f['cam_depression'] = round(min(1.0, emotion_data.get('depress',15)/100), 3)
    f['cam_combined']   = round(f['cam_anxiety']*f['cam_excitement'], 3)
    return f


def _make_training_data():
    np.random.seed(2024)
    n = 200
    def b(a,b,n): return np.clip(np.random.beta(a,b,n), 0, 1)
    c0 = np.column_stack([b(1.5,6,n),b(1,7,n),b(1,8,n),b(1,6,n),b(2,7,n),b(1.5,5,n),b(1,8,n),b(3,4,n),b(1,9,n),b(1.5,7,n),b(1,8,n),b(1.5,8,n),b(2,6,n),b(1,9,n),b(1,12,n)])
    c1 = np.column_stack([b(3,5,n),b(2.5,5,n),b(2,6,n),b(2,6,n),b(3,5,n),b(3,5,n),b(2,6,n),b(3.5,4,n),b(2,6,n),b(3,5,n),b(2,6,n),b(3,6,n),b(3,5,n),b(2,7,n),b(2,8,n)])
    c2 = np.column_stack([b(5,3,n),b(5,3,n),b(4,3,n),b(4,3,n),b(5,3,n),b(4,3,n),b(4,3,n),b(4,3,n),b(5,3,n),b(5,3,n),b(5,3,n),b(5,3,n),b(5,3,n),b(4,3,n),b(4,3,n)])
    c3 = np.column_stack([b(8,1.5,n),b(7,1.5,n),b(7,2,n),b(7,2,n),b(7,1.5,n),b(6,2,n),b(7,2,n),b(5,3,n),b(7,2,n),b(7,2,n),b(7,2,n),b(7,2,n),b(7,2,n),b(6,2,n),b(6,2,n)])
    return np.vstack([c0,c1,c2,c3]), np.array([0]*n+[1]*n+[2]*n+[3]*n)


class GambleML:
    def __init__(self):
        self.model = None; self.scaler = StandardScaler()
        self._load_or_train()

    def _load_or_train(self):
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            try:
                self.model = joblib.load(MODEL_PATH); self.scaler = joblib.load(SCALER_PATH); return
            except: pass
        self._train()

    def _train(self):
        X_s,y_s = _make_training_data(); X_r,y_r = self._load_real()
        X,y = (np.vstack([X_s,X_r]),np.concatenate([y_s,y_r])) if X_r is not None and len(X_r)>=5 else (X_s,y_s)
        self.scaler.fit(X); Xs = self.scaler.transform(X)
        self.model = GradientBoostingClassifier(n_estimators=200,learning_rate=0.05,max_depth=4,min_samples_leaf=8,subsample=0.8,random_state=2024)
        self.model.fit(Xs,y); joblib.dump(self.model,MODEL_PATH); joblib.dump(self.scaler,SCALER_PATH)
        print(f'[GambleML] Обучено: {len(X)} примеров')

    def _load_real(self):
        if not os.path.exists(DATASET_PATH): return None,None
        try:
            with open(DATASET_PATH) as f: data=json.load(f)
            if len(data)<3: return None,None
            return np.array([d['features'] for d in data]),np.array([d['label'] for d in data])
        except: return None,None

    def predict(self, features):
        X=np.array([[features[k] for k in FEATURE_NAMES]]); Xs=self.scaler.transform(X)
        level=int(self.model.predict(Xs)[0]); probs=self.model.predict_proba(Xs)[0]; imps=self.model.feature_importances_
        feat_imp=sorted([{'name':FEATURE_RU.get(n,n),'key':n,'value':round(float(features[n]),3),'importance':round(float(i*100),1)} for n,i in zip(FEATURE_NAMES,imps)],key=lambda x:x['importance'],reverse=True)
        return {'risk_level':level,'risk_label':RISK_LABELS[level],'confidence':round(float(probs[level]*100),1),
                'probabilities':{'norma':round(float(probs[0])*100,1),'zone':round(float(probs[1])*100,1),'medium':round(float(probs[2])*100,1),'heavy':round(float(probs[3])*100,1)},
                'feature_importance':feat_imp}

    def add_sample(self, features, label):
        data=[]
        if os.path.exists(DATASET_PATH):
            try:
                with open(DATASET_PATH) as f: data=json.load(f)
            except: data=[]
        data.append({'features':[features[k] for k in FEATURE_NAMES],'label':label})
        with open(DATASET_PATH,'w') as f: json.dump(data,f,ensure_ascii=False,indent=2)
        if len(data)%10==0: self._train()


_ml = None
def _get_ml():
    global _ml
    if _ml is None:
        if not SKLEARN_OK: raise ImportError('pip install scikit-learn joblib')
        _ml = GambleML()
    return _ml


def _build_llm_prompt(game_data, heart_data, emotion_data, ml_result, features):
    bets=game_data.get('bets',[]); outcomes=game_data.get('outcomes',[]); dts=game_data.get('decision_times',[]); bal0=game_data.get('initial_balance',1000); hr=heart_data.get('readings',[])
    if dts and len(dts)>1 and dts[0]>1_000_000:
        dts=[dts[i]-dts[i-1] for i in range(1,len(dts))]
    dts=[max(200,min(15000,d)) for d in dts]
    n=len(bets); final_bal=bal0+sum(outcomes)
    rounds_txt=[]
    for i in range(min(n,15)):
        bet=bets[i] if i<len(bets) else '?'; outcome=outcomes[i] if i<len(outcomes) else '?'
        dt_sec=round(dts[i]/1000,1) if i<len(dts) else '?'
        res='WIN' if isinstance(outcome,(int,float)) and outcome>0 else 'LOSS'
        rounds_txt.append(f"  R{i+1}: ставка={bet}₸ {res}({outcome}₸) за {dt_sec}с")
    hr_sample=hr[::max(1,len(hr)//8)][:8] if hr else []
    return f"""Ты — клинический психолог по игровой зависимости. Проанализируй сессию по DSM-5 критериям (F63.0).

ХРОНОЛОГИЯ ({n} раундов):
{chr(10).join(rounds_txt)}
Баланс: {bal0}₸ → {final_bal}₸ ({final_bal-bal0:+}₸)
Пульс: {' → '.join(str(v) for v in hr_sample)} уд/мин
Эмоции: тревога={emotion_data.get('anxiety',0)}% возбуждение={emotion_data.get('excite',0)}% подавленность={emotion_data.get('depress',0)}%

ML (sklearn) предварительно: уровень={ml_result['risk_level']} ({ml_result['risk_label']}) уверенность={ml_result['confidence']}%
ML признаки: импульсивность={round(features.get('impulsivity',0)*100)}% погоня={round(features.get('loss_chasing',0)*100)}% эскалация={round(features.get('bet_escalation',0)*100)}% ускорение={round(features.get('game_acceleration',0)*100)}%

Проанализируй глубже: как менялось поведение, паттерны погони за проигрышем, связь скорости и размера ставок.
Верни ТОЛЬКО JSON без markdown:
{{"risk_level":<0-3>,"risk_label":"<Норма|Зона риска|Средний риск|Высокий риск>","confidence":<0-100>,"ml_agreement":<true|false>,"key_observations":["наблюдение1","наблюдение2","наблюдение3"],"behavioral_pattern":"описание паттерна","reasoning":"объяснение диагноза","dsm5_criteria_met":<0-9>}}"""


def _call_groq(prompt, api_key):
    import urllib.request
    payload=json.dumps({"model":"llama-3.3-70b-versatile","messages":[{"role":"user","content":prompt}],"max_tokens":800,"temperature":0.15}).encode('utf-8')
    req=urllib.request.Request('https://api.groq.com/openai/v1/chat/completions',data=payload,
        headers={'Authorization':f'Bearer {api_key}','Content-Type':'application/json'},method='POST')
    try:
        with urllib.request.urlopen(req,timeout=25) as r:
            return json.loads(r.read().decode())['choices'][0]['message']['content'].strip()
    except Exception as e:
        print(f'[Groq] {e}'); return None


def _parse_llm(raw):
    if not raw: return None
    try:
        text=raw
        if '```' in text:
            for p in text.split('```'):
                p=p.strip()
                if p.startswith('json'): p=p[4:]
                if p.strip().startswith('{'): text=p.strip(); break
        s=text.find('{'); e=text.rfind('}')+1
        if s>=0 and e>s: return json.loads(text[s:e])
    except Exception as ex:
        print(f'[LLM parse] {ex}')
    return None


def analyze_session(game_metrics, heart_metrics, emotion_metrics, groq_api_key=None):
    features = extract_features(game_metrics, heart_metrics, emotion_metrics)
    ml_pred  = _get_ml().predict(features)

    result = {
        'risk_level':         ml_pred['risk_level'],
        'risk_label':         ml_pred['risk_label'],
        'confidence':         ml_pred['confidence'],
        'features':           features,
        'feature_importance': [{'name':x['name'],'value':round(x['value']*100,1)} for x in ml_pred['feature_importance']],
        'probabilities':      ml_pred['probabilities'],
        'vote_distribution':  {f'level_{i}':1 if ml_pred['risk_level']==i else 0 for i in range(4)},
        'ml_result':          ml_pred,
        'llm_result':         None,
        'analysis_mode':      'ml_only',
        'llm_observations':   [],
        'behavioral_pattern': '',
        'reasoning':          '',
        'dsm5_criteria':      0,
    }

    if not groq_api_key:
        groq_api_key = os.environ.get('GROQ_API_KEY','')

    if groq_api_key:
        try:
            prompt     = _build_llm_prompt(game_metrics, heart_metrics, emotion_metrics, ml_pred, features)
            raw        = _call_groq(prompt, groq_api_key)
            llm_parsed = _parse_llm(raw)
            if llm_parsed and 'risk_level' in llm_parsed:
                llm_lvl  = int(llm_parsed.get('risk_level', ml_pred['risk_level']))
                llm_conf = float(llm_parsed.get('confidence', ml_pred['confidence']))
                ml_lvl   = ml_pred['risk_level']
                ml_conf  = ml_pred['confidence']

                # Консенсус: LLM 60% + ML 40%
                if llm_lvl == ml_lvl:
                    final_lvl  = llm_lvl
                    final_conf = round(min(99, llm_conf*0.6 + ml_conf*0.4 + 5), 1)
                else:
                    # Берём более уверенный
                    final_lvl  = llm_lvl if llm_conf >= ml_conf else ml_lvl
                    final_conf = round(max(llm_conf, ml_conf)*0.75, 1)

                result.update({
                    'risk_level':         final_lvl,
                    'risk_label':         RISK_LABELS[final_lvl],
                    'confidence':         final_conf,
                    'llm_result':         llm_parsed,
                    'analysis_mode':      'hybrid',
                    'llm_observations':   llm_parsed.get('key_observations', []),
                    'behavioral_pattern': llm_parsed.get('behavioral_pattern',''),
                    'reasoning':          llm_parsed.get('reasoning',''),
                    'dsm5_criteria':      llm_parsed.get('dsm5_criteria_met', 0),
                    'ml_agreement':       llm_parsed.get('ml_agreement', True),
                    'vote_distribution':  {f'level_{i}':(0.6 if i==llm_lvl else 0)+(0.4 if i==ml_lvl else 0) for i in range(4)},
                })
                print(f'[Hybrid] ML={ml_lvl}({ml_conf}%) + LLM={llm_lvl}({llm_conf}%) → {final_lvl}({final_conf}%)')
            else:
                print('[GambleAI] LLM невалидный ответ — ML fallback')
        except Exception as e:
            print(f'[GambleAI] LLM error: {e}')

    return result


def add_confirmed_case(game_metrics, heart_metrics, emotion_metrics, label):
    features = extract_features(game_metrics, heart_metrics, emotion_metrics)
    _get_ml().add_sample(features, label)


if __name__ == '__main__':
    cases = [
        ('✅ Норма', {'bets':[100,110,90,100,80],'outcomes':[50,-80,30,60,-50],'decision_times':[4200,3800,5100,4500,3900],'initial_balance':1000},
         {'readings':[72,73,72,74,73],'baseline':72},{'anxiety':12,'excite':18,'depress':8}),
        ('⚠️  Зона риска', {'bets':[100,180,150,200,160],'outcomes':[-100,-180,80,-200,-160],'decision_times':[1200,1100,1400,900,1300],'initial_balance':1000},
         {'readings':[72,80,85,88,82],'baseline':72},{'anxiety':38,'excite':45,'depress':22}),
        ('🚨 Высокий риск', {'bets':[100,200,400,800,1000,800],'outcomes':[-100,-200,-400,200,-800,-600],'decision_times':[600,700,500,800,400,550],'initial_balance':1000},
         {'readings':[72,88,96,104,112,118],'baseline':72},{'anxiety':68,'excite':72,'depress':48}),
    ]
    for label,game,heart,emo in cases:
        r=analyze_session(game,heart,emo)
        print(f"{label}: {r['risk_level']} — {r['risk_label']} ({r['confidence']}%) [{r['analysis_mode']}]")