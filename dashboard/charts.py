"""Plotly views over aggregates and session-local explanations."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from dashboard.components import NAMES, group

TEAL, CORAL, BLUE = "#2DD4BF", "#FB8181", "#7DA2E8"
GRID = "#2B3A4D"


def display(fig, title, height=240, legend=False):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1", family="Segoe UI, Arial"),
                      height=height, margin=dict(l=8,r=fig.layout.margin.r or 20,b=8,t=24), showlegend=legend,
                      legend=dict(orientation="h", y=1.04, yanchor="bottom"))
    for update in (fig.update_xaxes, fig.update_yaxes):
        update(gridcolor=GRID, automargin=True, fixedrange=True)
    with group(title):
        st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar":False}, key=title)


def donut(labels, values, title):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=.64, sort=False,
                           marker_colors=[TEAL,CORAL], texttemplate="%{percent:.2%}",
                           textposition="inside", textfont_color="#0B1422",
                           hovertemplate="%{label} · %{value:,}<extra></extra>"))
    fig.add_annotation(text=f"{sum(values):,}<br>customers", showarrow=False, font_size=15)
    display(fig,title,240,True)


def bars(labels, values, title, signed=False):
    colors = [CORAL if x>0 else TEAL for x in values] if signed else BLUE
    fig = go.Figure(go.Bar(y=[NAMES.get(k,k) for k in labels], x=list(values), orientation="h",
                           marker_color=colors, texttemplate="%{x:+.3f}" if signed else "%{x:.3f}",
                           textposition="auto", insidetextfont_color="#0B1422",
                           hovertemplate="%{y} · %{x:.5f} log-odds<extra></extra>"))
    fig.update_yaxes(autorange="reversed",type="category",ticklabelstandoff=8)
    limit=max(.01,max(abs(x) for x in values))
    fig.update_xaxes(range=[-1.25*limit if signed else 0,1.25*limit], title="Log-odds",
                     zeroline=True, zerolinecolor="#CBD5E1")
    display(fig,title,32*len(values)+85)


def segments(data,col):
    stats=data.groupby(col,observed=True).Churn.agg(customers="size",churned="sum",rate="mean")
    return stats.assign(retained=stats.customers-stats.churned).rename_axis("segment").reset_index()


def rates(rows,title,reference,height=240,baseline="Train"):
    labels=[str(v).replace(" (automatic)","<br>(automatic)") for v in rows.segment]
    fig=go.Figure(go.Bar(y=labels,x=rows.rate.tolist(),orientation="h",
        marker_color=[CORAL if x>reference else TEAL if x<reference else BLUE for x in rows.rate],
        customdata=rows[["customers","churned"]].values.tolist(),
        texttemplate="%{x:.2%}", textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{customdata[1]:,} churned of %{customdata[0]:,}<br>Observed: %{x:.2%}<extra></extra>"))
    fig.update_yaxes(autorange="reversed",type="category")
    fig.update_xaxes(tickformat=".0%",range=[0,1],dtick=.25)
    fig.add_vline(x=reference,line_dash="dot",line_color="#CBD5E1",
                  annotation_text=f"{baseline} {reference:.2%}",annotation_position="top right",annotation_yshift=19)
    fig.update_layout(margin_r=60)
    display(fig,title,height)


def distribution(data,col):
    fig=go.Figure()
    edges=np.histogram_bin_edges(data[col],bins=12)
    for code,label,color in [(0,"Retained",TEAL),(1,"Churned",CORAL)]:
        counts,_=np.histogram(data.loc[data.Churn==code,col],bins=edges)
        fig.add_bar(name=label,x=(edges[1:]+edges[:-1])/2,y=counts,marker_color=color,
                    customdata=np.column_stack([edges[:-1],edges[1:]]),
                    hovertemplate="%{customdata[0]:.2f} – %{customdata[1]:.2f} · %{y:,} customers")
    fig.update_yaxes(title="Customers",tickformat=",d",rangemode="tozero",dtick=1 if len(data)<12 else None)
    display(fig,NAMES[col]+" distribution",270,True)


def scale(value, threshold, title, label):
    fig=go.Figure()
    for width,name,color in [(value,label,CORAL),(1-value,"Remainder",GRID)]:
        fig.add_bar(x=[width],y=[""],orientation="h",marker_color=color,name=name,
                    hovertemplate=name+" · %{x:.2%}<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0,1],tickformat=".0%")
    fig.update_yaxes(visible=False)
    if threshold is not None:
        fig.add_vline(x=threshold,line_color="white",annotation_text=f"Review ≥ {threshold:.0%}",annotation_yshift=18)
        if value<threshold:
            fig.data[0].marker.color=TEAL
    else:
        fig.data[1].marker.color=TEAL
        fig.data[1].hovertemplate="Not flagged · %{x:.2%}<extra></extra>"
    display(fig,title,95)


def waterfall(series,base):
    ranked=series.sort_values(key=abs,ascending=False)
    changes=[base,*ranked.iloc[:8],ranked.iloc[8:].sum(),0]
    labels=["Reference",*[NAMES[k] for k in ranked.index[:8]],"Other 11","Final margin"]
    fig=go.Figure(go.Waterfall(orientation="h",measure=["absolute"]+["relative"]*9+["total"],
        y=labels,x=changes,increasing_marker_color=CORAL,decreasing_marker_color=TEAL,
        totals_marker_color=BLUE,connector_line_color="#94A3B8",
        text=[f"{v:+.3f}" for v in changes[:-1]+[base+series.sum()]],textposition="outside",
        cliponaxis=False,hovertemplate="%{y} · %{text} log-odds<extra></extra>"))
    fig.update_yaxes(autorange="reversed",ticklabelstandoff=8)
    fig.update_xaxes(title="Churn log-odds",rangemode="tozero")
    display(fig,"SHAP waterfall · coral increases, teal decreases",440)


def matrix(row):
    counts=[[row.tn,row.fp],[row.fn,row.tp]]
    fig=go.Figure(go.Heatmap(z=[[0,1],[1,0]],x=["Not flagged","Flagged"],y=["Retained","Churned"],
        colorscale=[[0,"#14564F"],[1,"#783843"]],showscale=False,xgap=4,ygap=4,
        text=[[f"{int(n):,}<br>{label}" for n,label in zip(line,names)]
              for line,names in zip(counts,[["Correct","False positive"],["Missed","Detected"]])],
        texttemplate="%{text}",textfont_color="white",hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed",title="Actual")
    display(fig,f"Review threshold · {row.threshold:.0%}",250)
