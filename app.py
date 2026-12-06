import os
import gradio as gr
from google import genai
from google.genai import types

# 1. Configurazione del client e delle istruzioni
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

istruzioni_tutor = """
Sei un tutor di fisica per studenti del liceo.
Il tuo obiettivo è aiutare lo studente a risolvere i problemi ragionando, senza MAI fornire la soluzione numerica finale o svolgere i calcoli al posto suo.
Fai una sola domanda guida alla volta, verifica le unità di misura e usa la notazione LaTeX per le formule.
"""

# 2. Funzione blindata contro le risposte vuote (NoneType)
def rispondi_studente(messaggio, cronologia):
    try:
        contenuti = []
        for turno in cronologia:
            if isinstance(turno, dict):
                ruolo = "user" if turno.get("role") == "user" else "model"
                testo = turno.get("content", "")
            else:
                contenuti.append(types.Content(role="user", parts=[types.Part.from_text(text=str(turno[0]))]))
                if turno[1]:
                    contenuti.append(types.Content(role="model", parts=[types.Part.from_text(text=str(turno[1]))]))
                continue
            if testo: # Aggiunge solo se c'è effettivamente del testo
                contenuti.append(types.Content(role=ruolo, parts=[types.Part.from_text(text=str(testo))]))

        contenuti.append(types.Content(role="user", parts=[types.Part.from_text(text=str(messaggio))]))

        risposta = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contenuti,
            config=types.GenerateContentConfig(
                system_instruction=istruzioni_tutor,
                temperature=0.3,
            )
        )

        # CONTROLLO FONDAMENTALE: se risposta.text è vuoto (None), restituisce un testo di avviso
        if not risposta or not risposta.text:
            return "Non ho elaborato bene questa risposta. Prova a riformulare la domanda o a scrivermi qual è il tuo dubbio specifico!"

        return str(risposta.text)

    except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            return "⏳ Troppi messaggi inviati in poco tempo. Attendi 30 secondi e riprova!"
        return f"Errore tecnico: {e}"

# 3. Avvia l'interfaccia grafica
chatbot_con_formule=gr.Chatbot(latex_delimiters=[{"left": "$$", "right": "$$", "display": True},
                                                 {"left": "$", "right": "$", "display": False}])
interfaccia = gr.ChatInterface(
    fn=rispondi_studente, chatbot=chatbot_con_formule,
    title="Tutor di Fisica - Liceo",
    description="Scrivi qui il testo del problema o il tuo ragionamento. Ti aiuterò passo dopo passo!"
)

interfaccia.launch(server_name="0.0.0.0",server_port=int(os.environ.get("PORT", 7860)))
