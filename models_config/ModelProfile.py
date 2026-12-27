from dataclasses import dataclass
from typing import Optional

# ModelProfile base per modello Qwen3.8 27B
@dataclass
class ModelProfile:

    # --- KV-Cache configurazione ---

    # Abilita o disabilita l'espulsione selettiva dei token meno rilevanti dalla KV-cache quando si avvicina il limite massimo. False se MTP on.
    cache_eviction_enabled: Optional[bool] = False

    # Precisione numerica usata per memorizzare chiavi e valori nella KV-cache
    kv_cache_quantization: str = "f16"

    # Capacità della cache lato server/scheduler espressa in GB.
    cache_size: int = 4

    # Numero massimo di sequenze (richieste o flussi di generazione) gestite in parallelo dallo scheduler.
    max_num_seqs: int = 4

    # Tetto per il numero totale di token elaborati in un singolo batch dallo scheduler.
    max_num_batched_tokens: Optional[int] = 256

    # Tecnica di scheduling che suddivide i prompt lunghi in chunk e li unisce con la generazione di nuovi token per altre sequenze.
    dynamic_split_fuse: bool = True

    cache_interval_multiplier: Optional[int] = None

    # Riutilizza i blocchi di KV-cache già calcolati per prefissi di token identici tra richieste diverse. False se MPT on.
    enable_prefix_caching: bool = True

    # --- Cache eviction configurazione ---

    # Numero di token iniziali che vengono sempre preservati in cache.
    start_size: int = 256

    # Numero di token più recenti mantenuti sempre in cache.
    recent_size: int = 512

    # Dimensione massima della cache prima che scatti l'eviction per rientrare nel budget.
    max_cache_size: int = 65536

    # Modalità con cui vengono aggregati i punteggi di attenzione per decidere quali token intermedi sono meno importanti e quindi espellibili.
    aggregation_mode: str = "NORM_SUM"

    # Applica una rotazione posizionale ai token rimasti dopo l'espulsione di token intermedi.
    apply_rotation: bool = True

    # Dimensione della finestra di osservazione usata da logiche ispirate a SnapKV per stimare l'importanza dei token precedenti.
    snapkv_window_size: int = 8


    # --- Chat ---

    # Attiva il campionamento probabilistico invece della scelta puramente deterministica del token più probabile (greedy decoding).
    do_sample: bool = True

    # Fattore che scala i logit prima del softmax per controllare la "creatività" o casualità della scelta.
    temperature: float = 1.0

    # Nucleus sampling: considera solo il sottoinsieme più piccolo di token le cui probabilità sommate raggiungono almeno {valore}
    top_p: float = 0.95

    # Limita la scelta ai {valore} token con probabilità più alta prima di applicare top_p e temperatura.
    top_k: int = 20

    # Soglia minima relativa di probabilità rispetto al token più probabile (0.0 = disattivata).
    min_p: float = 0.0

    # Penalità fissa applicata ai token che sono già apparsi almeno una volta nel testo generato.
    presence_penalty: float = 1.5

    # Moltiplicatore/divisore applicato ai logit dei token già presenti nel contesto/output (1.0 = nessuna penalità).
    repetition_penalty: float = 1.0

    # Livello di impegno/lunghezza dedicato al ragionamento interno (chain-of-thought / thinking) prima della risposta finale, ove supportato dal modello/server.
    reasoning_effort: str = "medium"

    # Numero massimo di nuovi token che il modello può generare in una singola risposta.
    max_new_tokens: int = 16384

    # --- Draft model ---

    # Token candidati totali inviati al target model
    num_assistant_tokens: int = 3

    # Candidati per nodo dell'albero di ricerca
    branching_factor: int = 1

    # Profondità lookahead del draft model
    tree_depth: int = 0

    @classmethod
    def scelta_profile(cls, model_name: str) -> "ModelProfile":
        if "Qwen3.8" in model_name:
            return cls()
        if "Qwen3.5-9B" in model_name:
            return cls(
                cache_size=15
            )
        else:
            return cls(
                kv_cache_quantization="u8",
                cache_size=4,
                max_num_seqs=1,
                enable_prefix_caching=False,
                cache_eviction_enabled=False,
                max_new_tokens=2048,
                reasoning_effort="",
                )
