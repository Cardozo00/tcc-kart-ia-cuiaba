# Protótipo TCC — IA de kart no Kartódromo Internacional de Cuiabá

Protótipo do TCC **"Otimização de trajetórias em pistas por meio de aprendizado por reforço"** (UNIVAG — Engenharia de Software).

Uma rede neural aprende, do zero e por tentativa e erro, a pilotar um kart no **Kartódromo Internacional de Cuiabá – Parque Novo Mato Grosso**, no **traçado que o piloto realmente corre**, reconstruído em escala real a partir do projeto executivo da pista e do GPS do piloto. O kart do simulador é calibrado com a telemetria do kart real, e o objetivo é fazer uma volta mais rápida que a melhor volta do piloto.

> Backups: versão com 3 pistas fictícias em `~/Desktop/prototipo_tcc.zip`; versão só com o Traçado 2 (antes da telemetria) em `~/Desktop/prototipo_tcc_backup_2026-10-26.zip`.

## Resultados

Traçado do piloto (761,9 m), **física calibrada e validada** (ver "O kart"), **largada na saída da última curva** com o cronômetro abrindo na linha (como a volta rápida do piloto), avaliação determinística. Detalhes em [exports/ia_vs_piloto.png](exports/ia_vs_piloto.png).

| | Melhor volta | Setor 1 (reta, curvas 1–2) | Setor 2 | Setor 3 | Velocidade na linha | Máxima |
|---|---|---|---|---|---|---|
| Piloto (MyChron, melhor de 49 voltas válidas) | 34,598 s | 10,10 s | 12,21 s | 12,28 s | 98,3 km/h | 105,5 km/h |
| IA, PPO 3 camadas `[64, 64, 64]` com gSDE | **33,436 s (−1,16 s, −3,4%)** | 10,10 s | **11,38 s** | **11,95 s** | 99,3 km/h | 107,8 km/h |

**A IA bate o piloto por 1,16 s, com consistência:** 8 voltas seguidas entre 33,44 e 33,45 s, sem sair da pista.

- **Reta:** pilota como o piloto. Acelerador a fundo desde a saída da curva 8, cruza a linha a 99 km/h, chega a 108 km/h e freia forte para a curva 1.
- **Onde ganha (curva 3):** passa a 72–77 km/h, contra 57 km/h do piloto. Não é aderência a mais: a aceleração lateral máxima da IA na volta é 1,79 g, dentro do limite calibrado. A IA usa a largura toda da pista e faz um arco de ~27 m de raio, contra ~14 m da linha central. O piloto faz essa curva numa linha mais fechada; a validação mostrou que, na linha dele, ele já estava no limite. O ganho vem da **trajetória**.
- **Onde ainda perde:** na curva 1, que faz a ~72 km/h (o piloto, a ~84). Perde ~0,2 s nas curvas 1–2.

O modelo veio de continuar o treino do melhor modelo com gSDE (abaixo) por mais 6 milhões de passos (`train.py --continuar`).

> **Ressalva para o TCC.** A IA usa o grip máximo calibrado em todas as curvas e não se cansa nem erra. A comparação mostra o limite do kart com a física calibrada contra o desempenho real do piloto num dia. A física foi calibrada nas sessões mais lentas do dia (ver "O kart"), o que joga contra a IA.

### Como a reta foi corrigida: exploração gSDE

Antes, a rede ficava presa numa "velocidade de cruzeiro": usava 30–45% do acelerador, quase não freava e cruzava a linha a ~75 km/h. A causa estava na exploração do PPO. O ruído das ações era sorteado de novo a cada 0,05 s, então a rede nunca "experimentava" frear forte por meio segundo seguido, e por isso nunca aprendia que podia acelerar tudo na reta e frear depois. Com a **exploração gSDE** (*generalized State-Dependent Exploration*, Raffin et al., 2022), o ruído é uma função do estado mantida por vários passos, e a rede passa a testar ações sustentadas. Agora é o padrão do PPO (`sde_sample_freq=4`; `train.py --sde N` muda, `--sde 0` volta ao ruído antigo).

| Configuração (largada na saída da curva 8, penalidade −100) | Semente 0 | Semente 1 | Semente 2 | Média |
|---|---|---|---|---|
| Ruído independente a cada passo (antes) | 35,46 s | 34,87 s | 36,28 s | 35,54 s |
| gSDE, ruído renovado a cada 16 passos (0,8 s) | 35,63 s | **34,22 s** | 35,62 s | 35,16 s |
| gSDE, ruído renovado a cada 4 passos (0,2 s) — padrão | 34,98 s | 35,32 s | **34,05 s** | **34,78 s** |

O modelo de 34,22 s (gSDE 16, semente 1) foi o que aprendeu a reta como o piloto; continuando o treino dele por mais 6 milhões de passos, chegou aos 33,44 s do modelo atual do app. O de 34,05 s (gSDE 4, semente 2) ganhava o tempo nas curvas e continuava aliviando na reta; continuando o treino, ele fez uma volta de 33,83 s mas saiu da pista na seguinte, então foi descartado. Desde então, o `train.py` só guarda um modelo como "melhor" se a avaliação inteira terminar sem sair da pista. Modelos em `models/experimento_gsde/` e `models/experimento_gsde_continuado/`.

Outras tentativas antes do gSDE (média de 3 sementes, mesmas condições): velocidade de largada variada no treino (36,30 s, pior), volante como fração da aderência (36,73 s, pior), horizonte maior γ = 0,995 (36,05 s, 1 semente, pior), penalidade de saída −100 em vez de −400 (melhor: 35,54 × 36,28 s; virou o padrão).

**2 × 3 camadas ocultas** (largada na linha, penalidade −400, 4 milhões de passos, 3 sementes cada, mesmas condições):

| Rede | Média das sementes | Melhor | Pior |
|---|---|---|---|
| PPO 2 camadas `[64, 64]` | 38,228 s | 37,450 s | 39,350 s |
| PPO 3 camadas `[64, 64, 64]` | **35,272 s** | **34,911 s** | 35,622 s |

Nessa rodada, a rede de 3 camadas foi melhor em todas as sementes (2,96 s na média). Com a largada parada (rodada anterior), as duas tinham empatado. Os modelos e gráficos de cada rodada ficam em `models/arquivo_*/` e `exports/arquivo_*/`.

> Com a física anterior (picos de aderência e freio com as resistências contadas duas vezes), a IA "ganhava" por 1,70 s (32,89 s). A validação mostrou que aquela física deixava o kart frear 31% mais forte e entrar nas curvas ~4 km/h mais rápido que o kart real.

## A telemetria do piloto

| Item | Valor |
|---|---|
| Arquivos | 5 sessões `.xrk` do AiM MyChron (`data/telemetria/xrk/`) |
| Piloto / kart | VITOR / BRAVAR, campeonato Estadual MT, "Generic testing", 05/01/2025 |
| Canais usados | GPS a 25 Hz (posição e velocidade Doppler), voltas do cronômetro, RPM |
| Voltas | 55 voltas completas, **49 válidas** (sem box, sem atalho) |
| Melhor volta | **34,598 s** (sessão 0517; o MyChron marcou 34,596 s) |
| Média das 5 melhores | 34,707 s · volta ideal (melhores setores) 34,445 s |
| Velocidade | 105,5 km/h no fim da reta, 52,5 km/h na curva mais lenta |

O `.xrk` é binário e sem documentação pública. O leitor ([telemetria_xrk.py](telemetria_xrk.py)) foi escrito a partir da leitura dos arquivos byte a byte: blocos `<hCHS>` descrevem os canais, `(S` são amostras, `<hGPS>` são fixes do receptor u-blox (posição e velocidade em ECEF) e `<hLAP>` marca o fim de cada volta. O GPS é convertido ECEF → latitude/longitude (SIRGAS 2000) → UTM 21S → sistema local da pista.

Todas as voltas são **recronometradas pelo GPS** na linha de chegada do simulador (cruzamento interpolado entre dois fixes). Nas 32 voltas em que a linha do MyChron coincide com a nossa, a diferença média para o cronômetro dele é de 9 ms.

```bash
python telemetria_xrk.py          # resumo das sessões e voltas
```

## A pista

| Item | Valor |
|---|---|
| Traçado | o que o piloto corre: reta principal, grampo de baixo, miolo em S, contorno leste e ramal interno do norte |
| Comprimento | **761,9 m** (linha central) |
| Curvas | **8** (raio mínimo 12,4 m na curva 8, 13,9 m na curva 3) |
| Sentido | **anti-horário** (medido no GPS: o piloto desce a reta principal para o sul) |
| Largura | 7,7 a 12,7 m (mediana 8,7 m; 12 m na reta principal), do asfalto do projeto |
| Largada | linha de cronometragem usada pelo MyChron, na reta principal |

**Como a pista foi reconstruída** ([ferramentas/](ferramentas/)):

1. **Asfalto do projeto** ([extrair_asfalto_pdf.py](ferramentas/extrair_asfalto_pdf.py)). O PDF *Projeto Executivo – Geometria* é vetorial e preserva as camadas do CAD. A camada `pista` (todo o asfalto do kartódromo) é rasterizada a 10 cm por pixel e a folha é georreferenciada casando o eixo do Traçado 2 desenhado na folha 12 com a nossa linha central do Traçado 2 (escala 1:668, rotação −0,6°, resíduo mediano 31 cm). A folha 1 fornece os eixos de projeto de todos os ramais, usados na conferência.
2. **Registro do GPS** ([construir_tracado_piloto.py](ferramentas/construir_tracado_piloto.py)). O GPS do MyChron, sem correção diferencial, tem erro absoluto que muda de sessão para sessão. Cada sessão é transladada para casar com o asfalto (1,0 a 5,5 m): os pontos GPS sobre o asfalto passam de 74–92% para ~93,5%.
3. **Linha central**. A partir da trajetória média das 10 melhores voltas, raios perpendiculares encontram as bordas do asfalto do projeto e a linha é recentralizada; nas bifurcações (onde outro ramal se abre) o centro e a largura são interpolados.
4. **Correção pelo construído**. Em um trecho de ~76 m (o S entre as curvas 3 e 4) **as 49 voltas passam 6–7 m fora do asfalto do projeto**, sempre no mesmo lugar: a pista foi construída diferente do PDF. Ali a geometria segue o GPS; no resto, a pista só é deslocada o mínimo necessário para conter todas as voltas reais.

Conferência ([tracado_piloto_validacao.png](data/pista/tracado_piloto_validacao.png)): **100% dos pontos GPS das 49 voltas ficam dentro dos limites da pista** (a maior excursão é 0,3 m, o kart sobre a zebra), e a linha central fica a 51 cm (mediana) do eixo oficial de projeto onde os dois coincidem.

O Traçado 2 do projeto (1.153 m, 17 curvas) não é mais uma pista do simulador; a linha central dele (`data/pista/tracado2_linha_central.csv`) continua no projeto porque as ferramentas a usam para georreferenciar o PDF.

**Coordenadas:** sistema local em metros, `x = E − 597560,396` (Leste) e `y = N − 8290903,961` (Norte), UTM 21S / SIRGAS 2000.

## O kart (física calibrada e validada)

Modelo de massa pontual, integrado a 20 Hz (passo de 0,05 s), em [fisica.py](fisica.py). O mesmo módulo é usado pelo ambiente de treino, pela calibração e pela validação, então a física validada é exatamente a que a IA usa.

**Forças** (por unidade de massa):

```
acelerando:  a = acelerador × motor(v) − resistência(v)
freando:     a = −pedal × freio − resistência(v)
resistência(v) = c0 + c2·v²   (rolamento + arrasto, sempre aplicada, uma única vez)
```

Motor e freio passam pelos pneus e dividem o **círculo de atrito** com a força lateral: se a soma vetorial passar de μ·g, as duas são reduzidas na mesma proporção (o kart escorrega e faz menos curva do que pediu). O raio do círculo é diferente para curvas à esquerda e à direita. As resistências não passam pelos pneus.

**Calibração** ([importar_telemetria.py](ferramentas/importar_telemetria.py)) só com as sessões **0514, 0515 e 0516** (31 voltas). A sessão 0517 fica de fora para a validação.

| Parâmetro | Valor | Como |
|---|---|---|
| Aderência μ, curvas à esquerda | **1,80 g** | nível **sustentado**: em cada curva de cada volta, o maior valor da aceleração combinada mantido por 0,5 s; μ = percentil 90 desses eventos |
| Aderência μ, curvas à direita | **1,50 g** | idem, curvas à direita |
| Freio (nos pneus) | **4,82 m/s²** | desaceleração total mantida por 0,5 s (percentil 90 das frenagens) menos as resistências |
| Resistências | **0,245 + 0,00181·v² m/s²** | referências físicas: Crr 0,025; CdA 0,55 m²; 175 kg; ar a 1,15 kg/m³ |
| Motor | 3,2–3,4 m/s² até ~75 km/h, caindo depois | aceleração **líquida** medida a plena carga em trecho reto (lateral < 0,6 g; percentil 95 por faixa de 1 m/s, ajuste `a0 − c·v²`) **mais** as resistências |
| Velocidade máxima | 116 km/h | onde a aceleração líquida zera (não há evidência de limitador; na pista o kart chega a ~105–110 km/h) |

Por que assim:
- **Sustentado, não pico.** O modelo anterior usava o pico (percentil 99 de todas as amostras: 1,94 / 1,64 g) como se estivesse disponível a curva inteira, o que dava velocidades de curva otimistas.
- **Resistências uma vez só.** Antes, o freio era a desaceleração total medida (que já inclui arrasto e rolamento) e o ambiente somava arrasto e rolamento por cima: a frenagem simulada ficava 31% acima da real. E o arrasto só existia com o pé fora do acelerador.
- **Limitação dos dados.** O MyChron não grava acelerador nem freio, então o GPS mede só o efeito líquido e não separa motor de arrasto. Por isso o arrasto vem de referências físicas, e o motor e o freio são calibrados como "medido + resistências": a plena carga e na frenagem máxima, o modelo reproduz exatamente o que foi medido. A divisão só afeta acelerador parcial e ponto morto.

**Medidas do kart** ([vehicles.py](vehicles.py)): 1,90 m de comprimento, 1,40 m de largura (de pneu a pneu) e 1,05 m entre eixos.
- **Esterço:** o volante gira as rodas da frente até 9° e a curvatura sai do entre-eixos (modelo de bicicleta: curvatura = tan(ângulo)/1,05 m). 9° dão um raio mínimo de 6,6 m; a curva mais fechada do traçado (raio ~12 m) pede ~5°.
- **Limite de pista:** o kart está fora quando mais da metade dele (0,70 m) passa da linha branca, ou seja, quando o centro passa da linha. O piloto real nunca passou de 0,3 m além da borda nas 49 voltas.
- **Desenho:** proporções reais, ampliado 4× no mapa para ficar visível.

### Validação com sessão fora da calibração

[ferramentas/validar_fisica.py](ferramentas/validar_fisica.py) testa a física na sessão **0517** (18 voltas, incluindo a melhor volta do piloto), que não entrou na calibração. Sobre a **trajetória real** de cada volta, calcula o limite de um piloto perfeito com a física do simulador e compara com o que o kart real fez. Também compara aceleração e frenagem na mesma velocidade e carga lateral. Figura em [exports/validacao_fisica.png](exports/validacao_fisica.png).

| Grandeza (sessão 0517) | Modelo novo | Modelo anterior |
|---|---|---|
| Tempo de volta: limite do modelo × 5 melhores voltas reais | **−3,1%** | −5,4% |
| Tempos por setor (5 melhores) | −1,4% / −4,1% / −3,3% | −3,8% / −6,6% / −5,3% |
| Velocidade mínima nas curvas (média das 8) | **+0,7 km/h** | +3,8 km/h |
| Aceleração a plena carga (média por faixa) | **−0,15 m/s²** | −0,27 m/s² |
| Frenagem nas 25% frenagens mais fortes | **5,78 × 5,87 medidos (−1,4%)** | 7,67 (+31%) |

O limite do modelo deve ficar um pouco acima do piloto real (é um piloto perfeito na mesma trajetória), e não muito acima: o modelo novo fica 3% acima, com curvas e frenagem praticamente iguais às medidas.

**Validação cruzada** (cada sessão fica de fora uma vez e a física é recalibrada com as outras):

| Sessão fora | μ esq./dir. calibrado | Volta | Curvas | Aceleração | Frenagem |
|---|---|---|---|---|---|
| 0515 (17 voltas) | 1,86 / 1,55 g | −7,2% | +3,9 km/h | +0,15 m/s² | +6,1% |
| 0516 (11 voltas) | 1,84 / 1,55 g | −5,8% | +2,5 km/h | 0,00 m/s² | −2,1% |
| 0517 (18 voltas) | 1,80 / 1,50 g | −3,1% | +0,7 km/h | −0,15 m/s² | −1,4% |

Aceleração e frenagem batem em todas as sessões (erros centrados em zero). A distância até o limite nas curvas e no tempo diminui ao longo do dia: **a pista e o piloto ficaram mais rápidos de sessão para sessão**. A aderência sustentada medida sobe de 1,69 g (0514) para 1,89 g (0517), e a melhor volta cai de 35,44 s (0515) para 34,60 s (0517). Nas sessões anteriores, o piloto andou mais longe do limite, ou a pista tinha menos borracha.

**Limite na linha central** (sem trajetória de corrida): **34,39 s** com a física validada (era 33,1–33,6 s com a anterior). O piloto fez 34,60 s usando a trajetória de corrida.

## A rede neural

| Algoritmo | Tipo | Ações | Uso |
|---|---|---|---|
| **PPO** | ator-crítico, **3 camadas ocultas `[64, 64, 64]`** (antes `[64, 64]`) | contínuas: volante e acelerador/freio em [−1, 1] | **modelo principal** |
| DQN | rede Q, **3 camadas ocultas `[128, 128, 128]`** (antes `[128, 128]`) | 21 discretas (7 de volante × 3 de pedal) | comparação |

As duas redes neurais têm 3 camadas ocultas. A arquitetura é escolhida com `--arch` (`3x64`, `2x64`, `3x128`, `2x128`, `64,64,32`...); sem `--arch`, o PPO usa `3x64` e o DQN `3x128`. O experimento [comparar_redes.py](comparar_redes.py) treina a rede antiga (2 camadas) e a nova (3 camadas) com 3 sementes cada, nas mesmas condições, e gera `exports/comparacao_redes.png` e `.csv`.

**O que a rede vê** (18 números): velocidade; posição lateral na pista; seno e cosseno do erro de rumo; a velocidade máxima que o grip permite em 6 pontos à frente (3, 8, 15, 25, 40 e 60 m); a curvatura com sinal nesses pontos; a menor dessas velocidades; e a margem de frenagem. **A trajetória ideal e a do piloto nunca entram na observação**: a rede descobre sozinha onde frear e por onde passar.

**Recompensa:** metros percorridos a cada passo (com passo de tempo fixo, maximizar o progresso é minimizar o tempo de volta); +200 por volta completa; −100 ao sair da pista ou ficar parado (era −400, que deixava a rede mais cautelosa e mais lenta); pequena penalidade ao pedir mais grip do que existe. O kart está fora quando o centro dele passa da linha branca.

**Largada como na vida real:** na corrida, o piloto dá uma volta de aquecimento e só depois abre a volta rápida, cruzando a linha já em alta velocidade. No simulador, todo episódio (treino e avaliação) começa **na saída da última curva (curva 8), no início da reta principal**, 87 m antes da linha, com a velocidade (79,6 km/h), a posição e a direção que o piloto tinha ali na melhor volta. O kart acelera pela reta e **o cronômetro só abre quando ele cruza a linha de chegada** (o piloto cruza a 98,3 km/h). Se o kart sai da pista (ou fica parado), o episódio acaba e ele volta para a saída da curva 8.

## Instalação

```bash
cd prototipo_tcc
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usar

```bash
python train.py                                    # PPO 3x64, traçado do piloto, kart calibrado, 2M passos
python train.py --timesteps 4000000 --arch 2x64    # rede antiga, para comparar
python comparar_redes.py                           # experimento 2 x 3 camadas (6 treinos, ~30 min)
python relatorio_ia_piloto.py                      # melhor volta da IA x piloto: setores, delta, trajetórias
python train.py --continuar models/xxx.zip         # continua o treino de um modelo salvo
python main.py --algo ppo                          # carrega o último PPO treinado e executa
python main.py --algo ppo --train-new              # treina do zero dentro do app, vendo o kart
```

Na tela:
- **Mapa** com todo o asfalto do kartódromo ao fundo (cinza claro), o traçado ativo com zebras, grid e as 8 curvas numeradas; o traçado da volta da IA colorido pela velocidade, a melhor volta da IA em roxo e a do piloto em verde.
- **Fantasma do piloto:** um kart verde ("Vitor") refaz a melhor volta real ao lado da IA, no mesmo cronômetro, e o painel mostra o **delta ao vivo** (quanto a IA está à frente ou atrás no mesmo ponto da pista).
- **Gráfico velocidade × distância** da volta atual, da melhor volta da IA e do piloto.
- **Painel da rede neural** com as ativações ao vivo das 3 camadas ocultas.

| Tecla | Ação |
|---|---|
| `+` / `-` | velocidade da simulação (0,25x a 16x; 1x = tempo real) |
| `R` | reinicia o episódio |
| `S` | salva o modelo |
| `E` | exporta gráficos |
| `B` | reconfigurar |
| `Esc` | sair |

## Refazer a importação (se chegarem novos arquivos do piloto)

```bash
cp NOVOS_ARQUIVOS.xrk data/telemetria/xrk/
python ferramentas/construir_tracado_piloto.py    # registro do GPS + linha central + curvas
python ferramentas/importar_telemetria.py         # voltas, melhor volta, calibração do kart
python ferramentas/validar_fisica.py              # valida a física na sessão fora da calibração
```

As sessões usadas na calibração ficam em `SESSOES_CALIBRACAO`, no início de `importar_telemetria.py`.

`extrair_asfalto_pdf.py` só precisa rodar de novo se o PDF do projeto mudar (requer `pip install pymupdf`).

## Estrutura

```
prototipo_tcc/
├── main.py              # app: treino/execução das redes PPO e DQN
├── train.py             # treino headless paralelo + melhor modelo + curva de aprendizado
├── comparar_redes.py    # experimento: 2 x 3 camadas ocultas, várias sementes
├── relatorio_ia_piloto.py # melhor volta da IA x piloto (setores, delta, trajetórias)
├── telemetria_xrk.py    # leitor dos .xrk do MyChron + conversão de coordenadas
├── piloto.py            # referência do piloto para o simulador (melhor volta, fantasma)
├── tracks.py            # pistas (linha central, largura, curvatura, projeção x/y -> s/n)
├── fisica.py            # modelo físico do kart: motor, freio, resistências, círculo de atrito
├── vehicles.py          # o kart: medidas reais + parâmetros calibrados
├── environment.py       # MDP: física, recompensa, cronometragem, observação
├── gym_env.py           # wrapper Gymnasium
├── rl_runner.py         # DQN/PPO: arquiteturas, treino em thread, execução, avaliação
├── renderer.py          # Pygame: mapa, fantasma, telemetria, gráficos, rede neural
├── metrics.py           # métricas por episódio + gráficos PNG
├── ferramentas/         # extração do PDF, pista, importação/calibração e validação da física
├── data/kartodromo/     # asfalto de todo o kartódromo (do PDF) + eixos de projeto
├── data/pista/          # linha central e curvas do traçado (+ eixo do Traçado 2, usado pelas ferramentas)
├── data/telemetria/     # .xrk, voltas, melhor volta, registro do GPS, calibração e validação do kart
├── models/              # modelos treinados (models/comparacao: experimento das redes)
└── exports/             # gráficos
```

## Limitações conhecidas

- Física simplificada (massa pontual): não modela transferência de carga, pneu, relevo (a pista tem ~3 m de desnível) nem as zebras. A diferença esquerda/direita do μ pode ser do kart (motor de lado) ou do piloto; os dados não separam as duas causas.
- A posição real das zebras não está no projeto geométrico; no mapa elas são ilustrativas (ápice e saída de cada curva).
- No trecho em S onde a pista construída difere do PDF, a geometria vem só do GPS (largura padrão de 8 m do projeto).
- A telemetria é de um único dia, um piloto e um kart, e a pista evoluiu ao longo do dia (a aderência sustentada subiu ~12% da primeira à última sessão). A física foi calibrada nas sessões mais lentas (0514–0516), então é um pouco conservadora frente às condições da sessão 0517, onde está a melhor volta do piloto.
- Sem sensores de acelerador e freio, o arrasto e o rolamento vêm de referências físicas e não da telemetria. Isso afeta só acelerador parcial e ponto morto: a plena carga e na frenagem máxima o modelo reproduz o medido.
