# French to English comparison

## Bonjour, comment allez-vous ?

- **Browser SNCM** Hello, how do you go?
- **FP32, same chunks** Hello, how do you go?
- **FP32, before duplicate removal** Hello, how do you go?
- **OPUS-MT, whole input** Hello, how are you?

## Le train arrivera demain matin à neuf heures.

- **Browser SNCM** The train will be arrived at nine hours morning.
- **FP32, same chunks** The train will be arrived at nine hours morning.
- **FP32, before duplicate removal** The train will be arrived at nine hours morning.
- **OPUS-MT, whole input** The train will arrive tomorrow morning at nine o'clock.

## Longtemps, je me suis couché de bonne heure.

- **Browser SNCM** Long long, I sleep a good time.
- **FP32, same chunks** Long long, I sleep a good time.
- **FP32, before duplicate removal** Long long, I sleep a good time.
- **OPUS-MT, whole input** For a long time, I went to bed early.

## En 1815, M. Charles-François-Bienvenu Myriel était évêque de Digne.

- **Browser SNCM** In 1815 Mr. Charles-François-Bvenu My was a calmly of Digne.
- **FP32, same chunks** In 1815 Mr. Charles-François-Bvenu My was a calmly of Digne.
- **FP32, before duplicate removal** In 1815 Mr. Charles-François-B-Bvenu My was a calmly of Digne.
- **FP32, whole input** In 1815, Mr Charles-François-Bienven My was prevented from Digne.
- **OPUS-MT, whole input** In 1815, Charles-François-Bienvenu Myriel was bishop of Digne.

## L’année 1866 fut marquée par un événement bizarre, un phénomène inexpliqué et inexplicable que personne n’a sans doute oublié.

- **Browser SNCM** The 186 was marked by an bizarre event, an unexpulated and indeflicable phenomenon that no one has probably forgotten.
- **FP32, same chunks** The 186 was marked by an bizarre event, an unspoulated and indeflicable phenomenon that no one has probably forgotten.
- **FP32, before duplicate removal** The 1866 was marked by an bizarre event, an unspoulated and indeflicable phenomenon that no one has probably forgotten.
- **OPUS-MT, whole input** The year 1866 was marked by a strange event, an unexplained and inexplicable phenomenon that no one doubt forgot.

## Il ne s’était pas plutôt assis que la cloche sonna.

- **Browser SNCM** It was not rather reassure that the music cloopen.
- **FP32, same chunks** It was not rather ensured that the music cloopen.
- **FP32, before duplicate removal** It was not rather ensured that the music cloopen.
- **OPUS-MT, whole input** He didn't sit rather than the bell rang.

## Ce n’était point la nuit qu’elle craignait, mais le jour qui allait suivre.

- **Browser SNCM** It was not night it she surprised, but the day that was going.
- **FP32, same chunks** It was not night it she surprised, but the day that was going.
- **FP32, before duplicate removal** It was not night it she surprised, but the day that was going.
- **OPUS-MT, whole input** It was not the night that she feared, but the day that followed.

## À peine le vieillard eut-il refermé la porte que, du fond du jardin où la pluie courbait les roses, lui parvint cette même voix qu’il avait cru, depuis tant d’années, ne plus jamais entendre.

- **Browser SNCM** Basically the enlightened had closed door the door that, from of the garden where rain flood the rose, gave him the same voice that he had believed for so many years ever hear.
- **FP32, same chunks** Basically the brightness had closed the door that, from of the garden where rain flood the rose, gave him the same voice that he had believed for so many years ever hear.
- **FP32, before duplicate removal** Basically the brightness had had closed the door that, from of the garden where rain rain flood the rose, gave him the same voice that he had believed for so many years ever ever hear.
- **OPUS-MT, whole input** Barely had the old man closed the door that, from the back of the garden where the rain bent the roses, he had received the same voice that he had believed, for so many years, never again heard.
