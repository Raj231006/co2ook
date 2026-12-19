import sys, types, pandas as pd
from unittest.mock import MagicMock
log=[]
class Ctx:
    def __enter__(s): return s
    def __exit__(s,*a): return False
    def __getattr__(s,n): return lambda *a,**k: log.append((n,a))
st=types.ModuleType("streamlit")
st.set_page_config=lambda **k:None
st.cache_resource=lambda *a,**k:(lambda f:f) if not (a and callable(a[0])) else a[0]
st.sidebar=Ctx()
for n in ["header","markdown","caption","title","write","subheader","info","warning","error","metric","bar_chart","dataframe","stop"]:
    setattr(st,n,(lambda n: lambda *a,**k: log.append((n,a)))(n))
def stop(): raise SystemExit
st.stop=stop
st.number_input=lambda *a,**k:k.get("value",4)
st.checkbox=lambda *a,**k:False
st.text_input=lambda *a,**k:k.get("value","")
st.selectbox=lambda label,opts,**k:list(opts)[int(OPT.get(label,0))] if len(list(opts)) else None
st.text_area=lambda label,value="",**k:TEXT or value
st.columns=lambda spec:[Ctx() for _ in range(spec if isinstance(spec,int) else len(spec))]
st.data_editor=lambda df,**k:df
st.button=lambda *a,**k:False
st.expander=lambda *a,**k:Ctx()
st.spinner=lambda *a,**k:Ctx()
st.column_config=types.SimpleNamespace(CheckboxColumn=lambda *a,**k:None)
sys.modules["streamlit"]=st
sys.path.insert(0,".")
import io
for ex in ["Beef chilli","Creamy chicken pasta","Pancakes","Lamb curry","(my own recipe)"]:
    OPT={"Start from an example":["Beef chilli","Creamy chicken pasta","Pancakes","Lamb curry","(my own recipe)"].index(ex)}
    TEXT="" if ex!="(my own recipe)" else "2 cups soy sauce\nxyzzy"
    log.clear()
    src=open("./app.py").read()
    try: exec(compile(src,"app.py","exec"),{"__name__":"__main__"})
    except SystemExit: pass
    ms=[a for n,a in log if n=="metric"]
    print(ex,"->",[m[:2] for m in ms][:8])
