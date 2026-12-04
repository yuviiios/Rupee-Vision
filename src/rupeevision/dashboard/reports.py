"""Compact PDF research export built from the displayed fixing window."""

from io import BytesIO

import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from rupeevision.dashboard.data import UNITS


@st.cache_data(show_spinner=False, max_entries=20)
def research_pdf(code, observations, provenance):
    """Write a single-page note with source, range, statistics, and a rate chart."""
    stream = BytesIO()
    pdf = canvas.Canvas(stream, pagesize=A4)
    pdf.setTitle(f"RupeeVision | {code} fixing research")
    width, height = A4
    latest = observations.iloc[-1]
    rates = observations["rate"].to_numpy()
    pdf.setFillColor(colors.HexColor("#172437"))
    pdf.rect(0, height - 150, width, 150, fill=1, stroke=0)
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica", 11)
    pdf.drawString(46, height - 48, "RUPEEVISION   /   FX RESEARCH")
    pdf.setFont("Helvetica-Bold", 31)
    pdf.drawString(46, height - 91, f"{code} / INR")
    pdf.setFont("Helvetica", 11)
    pdf.drawString(46, height - 120, f"{UNITS[code]}  |  {len(rates):,} published fixings")
    pdf.setFillColor(colors.HexColor("#172437"))
    pdf.setFont("Helvetica", 12)
    pdf.drawString(46, height - 191, f"Selected window: {observations.iloc[0]['date']:%d %b %Y} to {latest['date']:%d %b %Y}")
    pdf.drawString(46, height - 215, f"Source: RBI/FBIL reference-rate archive   |   Snapshot: {provenance['as_of']}")
    for x, label, value in zip(
        (46, 216, 385), ("Last fixing", "Period change", "Range"),
        (f"{rates[-1]:,.4f}", f"{(rates[-1]/rates[0] - 1)*100:+.2f}%",
         f"{rates.min():.4f} to {rates.max():.4f}"), strict=True,
    ):
        pdf.setFont("Helvetica", 10)
        pdf.drawString(x, height - 260, label)
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(x, height - 280, value)
    bottom, top = height - 550, height - 325
    high, low = rates.max(), rates.min()
    span = high - low or 1
    left, right = 78, width - 46
    pdf.setFont("Helvetica", 9)
    for fraction in (0, .5, 1):
        if high == low and fraction:
            break
        y = bottom + fraction * (top - bottom)
        pdf.setStrokeColor(colors.HexColor("#DDE5EA"))
        pdf.line(left, y, right, y)
        pdf.drawRightString(left - 6, y - 3, f"{low + fraction * (high-low):.4f}")
    pdf.drawString(left, bottom - 18, f"{observations.iloc[0]['date']:%d %b %Y}")
    pdf.drawRightString(right, bottom - 18, f"{latest['date']:%d %b %Y}")
    plot = pdf.beginPath()
    for index, value in enumerate(rates):
        x = left + index * (right - left) / max(1, len(rates) - 1)
        y = bottom + (value - low) / span * (top - bottom)
        (plot.moveTo if index == 0 else plot.lineTo)(x, y)
    pdf.setStrokeColor(colors.HexColor("#117A61"))
    pdf.setLineWidth(1)
    pdf.drawPath(plot)
    if len(rates) == 1:
        pdf.circle(left, bottom, 2, fill=1, stroke=0)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(46, 58, "Published fixings are reference observations. This report excludes fees and spreads.")
    pdf.save()
    return stream.getvalue()
