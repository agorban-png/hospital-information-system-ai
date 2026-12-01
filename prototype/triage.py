import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
rng = np.random.default_rng(42)
features = ['age','pulse','sbp','dbp','spo2','resp_rate','consciousness','bleeding','pain','complaint','history']
labels = ['нетермінова','термінова','критична']
# Синтетичні профілі: 300 незалежних умовних пацієнтів на клас.
rows = []
for k in range(3):
    for i in range(300):
        centers = [(78,120,78,98,16,2),(105,115,75,94,23,6),(135,85,55,86,32,8)][k]
        pulse,sbp,dbp,spo2,resp,pain = [int(round(rng.normal(m,s))) for m,s in zip(centers,[13,15,10,2,4,2])]
        rows.append([int(rng.integers(18,86)),pulse,sbp,dbp,min(100,max(60,spo2)),max(5,resp),int(rng.random()<[0,.03,.35][k]),int(rng.random()<[0,.05,.25][k]),min(10,max(0,pain)),int(rng.random()<[.1,.6,.85][k]),int(rng.random()<.3),labels[k]])
df = pd.DataFrame(rows,columns=features+['triage'])
# Один запис = один умовний пацієнт, тому перетину пацієнтів немає.
train, rest = train_test_split(df,test_size=.4,stratify=df.triage,random_state=42)
val,test = train_test_split(rest,test_size=.5,stratify=rest.triage,random_state=42)
model = RandomForestClassifier(n_estimators=150,max_depth=8,random_state=42)
model.fit(train[features],train.triage)
print('Записів:',len(df),'Навчання / валідація / тест:',len(train),len(val),len(test))
print(df.head().to_string(index=False))

# Вибір демонстраційного порога за валідацією: найбільше покриття
# серед порогів із точністю прийнятих прогнозів не менше 95%.
vp = model.predict_proba(val[features]); vy = model.classes_[vp.argmax(axis=1)]
threshold = 1.01
for t in [.6,.7,.8,.9,.95]:
    mask = vp.max(axis=1)>=t
    if mask.any() and accuracy_score(val.triage[mask],vy[mask])>=.95:
        threshold=t; break
pred = model.predict(test[features])
acc = accuracy_score(test.triage,pred)
rec = recall_score(test.triage,pred,labels=['критична'],average=None)[0]
print('Поріг:',threshold,'Accuracy:',round(acc,4),'Recall критичних:',round(rec,4))
print(pd.DataFrame(confusion_matrix(test.triage,pred,labels=labels),index=labels,columns=labels))

def prototype(record, available=True):
    # К4: умовне правило DP-03, не клінічний протокол.
    if record.get('consciousness') == 1 or record.get('bleeding') == 1:
        return {'status':'ескалація','category':None,'confidence':None,'reason':'демонстраційний сигнал небезпеки'}
    if any(pd.isna(record.get(f)) for f in features) or not record.get('fresh',False) or not available:
        return {'status':'ручна оцінка','category':None,'confidence':None,'reason':'неповні/неактуальні дані або ШІ недоступний'}
    # К7: прогноз; К4: DP-04, перевірка впевненості.
    x = pd.DataFrame([{f:record[f] for f in features}])
    probs = model.predict_proba(x)[0]; confidence=float(probs.max())
    if confidence < threshold:
        return {'status':'ручна оцінка','category':None,'confidence':confidence,'reason':'низька впевненість'}
    return {'status':'підтвердження','category':model.classes_[probs.argmax()], 'confidence':confidence,'reason':'прогноз моделі; потрібна перевірка людиною'}
# DP-05: тільки людина визначає остаточну категорію; черга тут не змінюється.
base=dict(zip(features,[35,75,120,80,99,15,0,0,1,0,0])); base['fresh']=True
cases=[('1',base,'нетермінова',True),('2',dict(base,pulse=108,spo2=93,resp_rate=24,pain=6,complaint=1),'термінова',True),('3',dict(base,pulse=140,sbp=80,dbp=50,spo2=85,resp_rate=34,pain=9,complaint=1),'критична',True),('4',dict(base,consciousness=1),'ескалація',True),('5',dict(base,spo2=None),'ручна оцінка',True),('6',dict(base,fresh=False),'ручна оцінка',True),('7',base,'ручна оцінка',False)]
results=[]
for name,r,expected,available in cases:
    out=prototype(r,available); actual=out['category'] or out['status']
    results.append([name,expected,actual,out['confidence'],expected==actual])
result=pd.DataFrame(results,columns=['ID','Очікувано','Отримано','Впевненість','Коректно'])
print(result.to_string(index=False))
print('Коректних сценаріїв:',sum(result['Коректно']),'з',len(result))