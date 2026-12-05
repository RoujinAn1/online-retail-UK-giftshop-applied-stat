import io, zipfile
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans

st.set_page_config(page_title='The Retail Observatory', page_icon='◈', layout='wide')
import plotly.io as pio
PALETTE=['#245D83','#B18A43','#687E70','#A34F43','#6D668C','#547F92']
pio.templates['editorial']=go.layout.Template(layout=go.Layout(
    font=dict(family='Arial, sans-serif',size=13,color='#25292C'),
    paper_bgcolor='#F6F3ED',plot_bgcolor='#F6F3ED',colorway=PALETTE,
    title=dict(font=dict(family='Georgia, serif',size=23,color='#171B20'),x=0),
    xaxis=dict(showgrid=False,showline=True,linecolor='#B8B5AF',zeroline=False),
    yaxis=dict(gridcolor='#DDD9D1',showline=False,zerolinecolor='#B8B5AF'),
    hoverlabel=dict(bgcolor='#20252A',font_color='#FFFFFF',font_size=13),
    legend=dict(orientation='h',y=-0.22),margin=dict(l=35,r=25,t=65,b=75)))
pio.templates.default='editorial'
px.defaults.template='editorial'
px.defaults.color_discrete_sequence=PALETTE
st.markdown("""<style>
.stApp {background:#F6F3ED;}
[data-testid="stSidebar"] {background:#20252A; color:#F6F3ED;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] label, [data-testid="stSidebar"] p {color:#F6F3ED !important;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {background:#E8E4DC; color:#20252A;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {color:#20252A !important;}
.block-container {max-width:1500px;padding-top:2.8rem;padding-bottom:4rem;}
h1,h2,h3 {font-family:Georgia,'Times New Roman',serif !important;letter-spacing:-.035em;}
[data-testid="stMetric"] {border-top:3px solid #B18A43;padding:1rem .6rem;background:#ECE8E0;}
[data-testid="stMetricValue"] {font-family:Georgia,serif;font-weight:500;}
[data-testid="stPlotlyChart"] {border-top:1px solid #C8C4BB;padding-top:.7rem;}
.editorial-kicker {font-size:.73rem;letter-spacing:.19em;font-weight:700;color:#245D83;text-transform:uppercase;}
.editorial-masthead {font-family:Georgia,serif;font-size:clamp(2.5rem,5vw,4.5rem);font-weight:700;line-height:1.05;letter-spacing:-.055em;color:#20252A;margin:.35rem 0;}
.editorial-rule {border-bottom:3px double #20252A;margin:1.1rem 0 1.4rem;}
</style>""",unsafe_allow_html=True)
URL='https://archive.ics.uci.edu/static/public/352/online+retail.zip'
@st.cache_data(show_spinner='Loading UCI transactions…')
def load(raw=None, name=''):
    if raw is None:
        r=requests.get(URL,timeout=120); r.raise_for_status(); raw=r.content; name='data.zip'
    if name.endswith('.zip'):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            raw=z.read(next(n for n in z.namelist() if n.endswith('.xlsx')))
        name='data.xlsx'
    df=pd.read_csv(io.BytesIO(raw),dtype={'InvoiceNo':str,'StockCode':str}) if name.endswith('.csv') else pd.read_excel(io.BytesIO(raw),dtype={'InvoiceNo':str,'StockCode':str})
    df['InvoiceDate']=pd.to_datetime(df.InvoiceDate); df['Revenue']=df.Quantity*df.UnitPrice
    return df
@st.cache_data
def products(df):
    return df.groupby('Description',dropna=False).agg(Total_Quantity=('Quantity','sum'),Total_Revenue=('Revenue','sum'),Avg_Price=('UnitPrice','mean'),Min_Price=('UnitPrice','min'),Max_Price=('UnitPrice','max')).reset_index()
@st.cache_data
def seasonal(df):
    p=products(df); selected=p.query('Total_Quantity > 0 and Total_Revenue > 0').nlargest(20,'Total_Revenue').Description.dropna().tolist()
    dates=pd.date_range('2010-12-01','2011-11-30'); months=dates.to_period('M')
    daily=df[df.Description.isin(selected)].groupby([df.InvoiceDate.dt.normalize(),'Description']).Quantity.sum().unstack().reindex(index=dates,columns=selected).fillna(0)
    rows=[]
    for product in selected:
        for m in months.unique():
            a=daily.loc[months==m,product]; b=daily.loc[months!=m,product]; t,p=stats.ttest_ind(a,b,equal_var=False)
            x,y=a.mean(),b.mean(); rows.append(dict(Description=product,Month=str(m),Monthly_Mean=x,Monthly_SD=a.std(),Baseline_Mean=y,Difference=x-y,Percent_Change=100*(x-y)/y if y>0 else np.nan,t_statistic=t,p_value=p,Log2FC=np.log2((x+1)/(y+1)) if min(x,y)>=0 else np.nan))
    q=pd.DataFrame(rows); valid=q.p_value.notna(); q['Adjusted_p']=np.nan
    if valid.any(): q.loc[valid,'Adjusted_p']=multipletests(q.loc[valid,'p_value'],method='fdr_bh')[1]
    return q,daily,selected
@st.cache_data
def baskets(df):
    # Sparse equivalent of notebook's positive net invoice-product matrix.
    a=df.groupby(['InvoiceNo','Description']).Quantity.sum(); a=a[a>0].reset_index(); n=a.InvoiceNo.nunique()
    counts=a.groupby('Description').size().sort_values(ascending=False); top=counts.nlargest(50).index
    X=pd.crosstab(a.loc[a.Description.isin(top),'InvoiceNo'],a.loc[a.Description.isin(top),'Description'])
    X=X.reindex(index=a.InvoiceNo.unique(),columns=top,fill_value=0).astype(float)
    prob=X.mean(); support=X.T@X/n; lift=support/np.outer(prob,prob); np.fill_diagonal(lift.values,np.nan)
    order=leaves_list(linkage(pdist(X.T.astype(bool),metric='jaccard'),method='average'))
    pca=PCA(n_components=min(20,*X.shape),random_state=42); scores=pca.fit_transform(normalize(X.T,norm='l2',axis=1)); pc=pd.DataFrame(scores,index=top,columns=[f'PC{i+1}' for i in range(scores.shape[1])]); pc['Cluster']=KMeans(n_clusters=min(6,len(pc)),random_state=42,n_init=10).fit_predict(pc[['PC1','PC2']]).astype(str)
    return counts.rename('Invoice_Count').to_frame().assign(Invoice_Penetration=lambda x:100*x.Invoice_Count/n),support,lift,prob,pc,pca.explained_variance_ratio_,list(top[order]),X

def chart(fig):
    fig.update_layout(template='editorial',hovermode='closest')
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'scrollZoom':True,'toImageButtonOptions':{'format':'png','scale':3}})
def download(df,name): st.download_button('Download table (CSV)',df.to_csv(index=False),name+'.csv','text/csv')
st.markdown('<div class="editorial-kicker">Market intelligence &nbsp; / &nbsp; Data desk</div><div class="editorial-masthead">The Retail Observatory</div><div class="editorial-rule"></div>',unsafe_allow_html=True)
st.caption('Applied Statistics and Data Science I · Online Retail · UCI · 2010–2011')
st.sidebar.markdown('## The Observatory\nMARKET INTELLIGENCE · 2010–11')
u=st.sidebar.file_uploader('Optional: upload original UCI CSV, XLSX or ZIP',type=['csv','xlsx','zip'])
try: df=load(u.getvalue(),u.name) if u else load()
except Exception as e: st.error(f'Could not load data. Upload the original dataset using the sidebar. {e}'); st.stop()
page=st.sidebar.radio('Explore',['Overview','Product explorer','Monthly demand','Product affinity','PCA & clustering','Cart explorer','Methods'])
st.sidebar.caption('Net quantity and revenue include negative transactions. Inference and affinity use the full dataset.')
st.header(page)
if page=='Overview':
    countries=st.multiselect('Countries',sorted(df.Country.dropna().unique()))
    bounds=(df.InvoiceDate.min().date(),df.InvoiceDate.max().date()); dr=st.date_input('Date range',bounds,min_value=bounds[0],max_value=bounds[1]); d=df if not countries else df[df.Country.isin(countries)]
    if len(dr)==2: d=d[d.InvoiceDate.dt.date.between(*dr)]
    for c,(label,val) in zip(st.columns(4),[('Net revenue',f'£{d.Revenue.sum():,.0f}'),('Net units',f'{d.Quantity.sum():,}'),('Invoices',f'{d.InvoiceNo.nunique():,}'),('Descriptions',f'{d.Description.nunique():,}')]): c.metric(label,val)
    overview_metric=st.radio('Trend metric',['Revenue','Quantity','Invoices'],horizontal=True); frequency=st.radio('Time resolution',['Monthly','Weekly','Daily'],horizontal=True); periods={'Monthly':'M','Weekly':'W','Daily':'D'}; grouped=d.groupby(d.InvoiceDate.dt.to_period(periods[frequency]).astype(str)); m=(grouped.InvoiceNo.nunique() if overview_metric=='Invoices' else grouped[overview_metric].sum()).reset_index(name=overview_metric); chart(px.line(m,x='InvoiceDate',y=overview_metric,markers=True,title=f'{frequency} {overview_metric.lower()}'));  chart(px.bar(d.groupby('Country').Revenue.sum().nlargest(15).reset_index(),x='Country',y='Revenue')); chart(px.bar(products(d).nlargest(20,'Total_Revenue').sort_values('Total_Revenue'),x='Total_Revenue',y='Description',orientation='h'))
    st.subheader('November revenue hypothesis test (full dataset)'); s=df.set_index('InvoiceDate').Revenue.resample('D').sum().loc['2011-01-01':'2011-11-30']; a=s.loc[:'2011-10-31']; b=s.loc['2011-11-01':]; t,p=stats.ttest_ind(b,a,equal_var=False,alternative='greater'); rng=np.random.default_rng(42); boot=np.array([rng.choice(b,len(b),replace=True).mean()-rng.choice(a,len(a),replace=True).mean() for _ in range(5000)]); lo,hi=np.quantile(boot,[.025,.975]); st.write(f'Welch t = {t:.3f}; one-sided p = {p:.3g}; mean difference £{b.mean()-a.mean():,.0f}; bootstrap 95% CI £{lo:,.0f} to £{hi:,.0f}.'); chart(px.box(pd.DataFrame({'Daily revenue':pd.concat([a,b]).values,'Period':['Jan–Oct']*len(a)+['November']*len(b)}),x='Period',y='Daily revenue',points='all')); chart(px.histogram(x=boot,labels={'x':'Bootstrap difference in daily revenue (£)'}))
elif page=='Product explorer':
    p=products(df).dropna(subset=['Description']); positive=st.checkbox('Only positive net quantity and revenue',True); p=p.query('Total_Quantity > 0 and Total_Revenue > 0') if positive else p; log=st.checkbox('Log axes (positive values only)',True); v=p.query('Total_Quantity > 0 and Total_Revenue > 0') if log else p; chart(px.scatter(v,x='Total_Quantity',y='Total_Revenue',hover_name='Description',hover_data=['Avg_Price'],log_x=log,log_y=log)); cap=st.slider('Maximum average price (£)',1,1000,100); chart(px.scatter(p[p.Avg_Price.between(0,cap)].reset_index(),x='index',y='Avg_Price',hover_name='Description')); chosen=st.multiselect('Compare products',p.Description.tolist(),default=p.nlargest(3,'Total_Revenue').Description.tolist()); metric=st.radio('Monthly metric',['Revenue','Quantity'],horizontal=True); d=df[df.Description.isin(chosen)].copy(); d['Month']=d.InvoiceDate.dt.to_period('M').astype(str); chart(px.line(d.groupby(['Month','Description'])[metric].sum().reset_index(),x='Month',y=metric,color='Description',markers=True)); st.dataframe(p[p.Description.isin(chosen)]); download(p,'products')
elif page=='Monthly demand':
    q,daily,selected=seasonal(df); alpha=st.slider('FDR threshold',.01,.20,.05,.01); metric=st.selectbox('Heatmap effect',['Log2FC','Percent_Change','Difference']); min_effect=st.number_input('Minimum absolute effect to mark',min_value=0.0,value=0.0); shown=st.multiselect('Products on heatmap',selected,default=selected); shown=shown or selected; z=q.pivot(index='Description',columns='Month',values=metric).reindex(shown); p=q.pivot(index='Description',columns='Month',values='Adjusted_p').reindex_like(z); stars=np.where((p<alpha)&(z.abs()>=min_effect),'★',''); fig=go.Figure(go.Heatmap(z=z.values,x=z.columns,y=z.index,text=stars,texttemplate='%{text}',customdata=p.values,colorscale=[[0,'#A34F43'],[.5,'#F6F3ED'],[1,'#245D83']],zmid=0,hovertemplate='%{y}<br>%{x}<br>Effect: %{z:.3f}<br>FDR p: %{customdata:.3g}<extra></extra>')); fig.update_layout(height=700,yaxis_autorange='reversed'); chart(fig); st.caption('Stars mark results satisfying both selected FDR and absolute effect thresholds; correction remains across all valid product-month tests.'); prod=st.selectbox('Product',selected); month=st.selectbox('Month',sorted(q.Month.unique())); r=q[(q.Description==prod)&(q.Month==month)]; st.dataframe(r,hide_index=True); a=daily[prod]; groups=np.where(a.index.to_period('M').astype(str)==month,month,'Remaining months'); chart(px.box(pd.DataFrame({'Daily net quantity':a.values,'Period':groups}),x='Period',y='Daily net quantity',points='all')); chart(px.line(q[q.Description==prod],x='Month',y='Monthly_Mean',markers=True)); st.dataframe(q.sort_values('Adjusted_p'),hide_index=True); download(q,'monthly_tests'); st.caption('One observed annual cycle; daily independence is assumed, not established.')
elif page in ['Product affinity','PCA & clustering','Cart explorer']:
    counts,support,lift,prob,pc,variance,order,X=baskets(df)
    if page=='Product affinity':
        mode=st.radio('Association metric',['Log2 lift','Support','Conditional probability'],horizontal=True); clustered=st.checkbox('Jaccard hierarchical order',True); labels=order if clustered else list(lift.index); mat=np.log2(lift.where(lift>0)) if mode=='Log2 lift' else support if mode=='Support' else support.div(prob,axis=0); mat=mat.loc[labels,labels]; fig=go.Figure(go.Heatmap(z=mat.values,x=labels,y=labels,colorscale=[[0,'#A34F43'],[.5,'#F6F3ED'],[1,'#245D83']] if mode=='Log2 lift' else [[0,'#F6F3ED'],[1,'#245D83']],zmid=0 if mode=='Log2 lift' else None)); fig.update_layout(height=850); chart(fig); prod=st.selectbox('Explore associations for',labels); assoc=pd.DataFrame({'Support':support.loc[prod],'Lift':lift.loc[prod],'P(other | selected)':support.loc[prod]/prob[prod]}).drop(index=prod).sort_values('Lift',ascending=False); st.dataframe(assoc); profile=counts.join(products(df).set_index('Description')[['Total_Revenue']],how='inner').reset_index(); chart(px.scatter(profile,x='Invoice_Penetration',y='Total_Revenue',hover_name='Description')); download(assoc.reset_index(),'associations')
    elif page=='PCA & clustering':
        k=[c for c in pc if c.startswith('PC')]; x=st.selectbox('X axis',k); y=st.selectbox('Y axis',k,index=1); clusters=st.multiselect('Visible clusters',sorted(pc.Cluster.unique()),default=sorted(pc.Cluster.unique())); chart(px.scatter(pc[pc.Cluster.isin(clusters)].reset_index(),x=x,y=y,color='Cluster',hover_name='Description',labels={x:f'{x} ({variance[k.index(x)]:.1%})',y:f'{y} ({variance[k.index(y)]:.1%})'})); chart(px.line(x=np.arange(1,len(variance)+1),y=variance*100,markers=True,labels={'x':'Principal component','y':'Explained variance (%)'})); st.caption('L2-normalized product purchasing profiles; six K-means clusters fitted to PC1 and PC2, as in the notebook.'); download(pc.reset_index(),'pca')
    else:
        cart=st.multiselect('Select products in a basket',list(X.columns)); min_n=st.slider('Minimum matching historical invoices',1,50,5); st.caption('Exploratory extension: exact basket conditional frequencies among the top 50 products, not a validated prediction model.');
        if cart:
            match=X[cart].eq(1).all(axis=1); n=int(match.sum()); st.metric('Matching invoices',n)
            if n>=min_n:
                rec=X.loc[match].mean().drop(cart); out=pd.DataFrame({'Conditional probability':rec,'Lift':rec/prob.drop(cart),'Matching purchases':X.loc[match].sum().drop(cart)}).sort_values('Conditional probability',ascending=False); rank_by=st.selectbox('Rank recommendations by',['Conditional probability','Lift','Matching purchases']); top_n=st.slider('Recommendations to display',5,30,10); out=out.sort_values(rank_by,ascending=False); st.dataframe(out.head(top_n)); download(out.reset_index(),'cart_recommendations'); chart(px.bar(out.head(top_n).reset_index(),x=rank_by,y='Description',orientation='h'))
            else: st.warning('Too few historical invoices for this basket.')
else:
    st.markdown('''### Statistical methodology\n- Products are grouped by Description, retaining negative quantities and revenue as in the notebook. Administrative descriptions are not silently removed.\n- November 2011 versus January–October: one-sided Welch test and 5,000 bootstrap resamples.\n- Top 20 positive-net revenue products: 12 complete months, missing daily transactions filled with zero, two-sided Welch tests versus remaining months, Benjamini–Hochberg across all valid tests. Log2 fold change uses a +1 pseudocount and nonnegative means.\n- Invoice purchase means positive net quantity within invoice and description. Top 50 by invoice count; support, lift, Jaccard average linkage, L2-normalized PCA, and six clusters on PC1–PC2.\n- Cart explorer is an added descriptive tool; the notebook random forest is not deployed.\n- No adjustment for daily autocorrelation, promotions, or repeated annual cycles; results are exploratory.\n- Source: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online-retail).''')
