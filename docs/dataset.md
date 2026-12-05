# Деректер жинақтары

Аудио файлдар git-ке жүктелмейді: әндер авторлық құқықпен қорғалған (ашық репозиторийде тарату — рұқсатсыз жариялау), әрі көлемі ≈ 4 ГБ. Мұнда тек тізімдері берілген — қайта жинау немесе тексеру үшін.

| Жинақ | Қалта | Көлемі | Не үшін |
|---|---|---|---|
| Салыстыру кітапханасы | `data/library/` | 526 ән | Плагиат, кавер және мәтінмен іздеу индекстері |
| Қазақ каверлері | `data/kz_covers/` | 54 кавер (28 жұп) | Плагиат тексерісінің қазақ әндеріндегі бағасы (`python -m src.kz_covers_eval`) |
| GTZAN | `data/gtzan/` | 1000 трек, 10 жанр | Жанр модельдерін оқыту және бағалау (Tzanetakis & Cook, 2002) |
| Covers80 | `data/covers80/` | 80 жұп | Каверлерді табудың стандартты бағасы (Ellis, 2007) |
| ЖИ детекторы | `data/ai_detect/` | ЖИ және адам жазған әндердің 30 с үзінділері | ЖИ детекторын оқыту |

Кітапханадағы бірдей жазбалар (дыбыс саусақ ізі бойынша 7 жұп) алынып тасталған, әр әннің бір нұсқасы қалды.

## Қазақ каверлері: кавер → түпнұсқа

Жұптар файл атауы бойынша табылып, қолмен тексерілді. Соңғы екі жол — кітапханада екі нұсқасы да бар әндер (екі бағытта сұралады).

| # | Кавер | Түпнұсқа (кітапханада) |
|---|---|---|
| 1 | Bol Janimda (cover Toregali) - Auka | Toregali Toreali Bol zanymda Toi xit |
| 2 | Gashygym (Cover) - Qanay | Gashygym - Урумбаев Махмуд |
| 3 | Janze (cover) - Мұса Бауыржанұлы | Janze - Хамдам Собиров |
| 4 | Kelem deshi (cover) - Arsen | Qanat Umbetov Aliia Abiken Kelem desi |
| 5 | SEN KELERSIN cover - Auka & Gadilbek Zhanay | Сен келерсiң бір күні - МузАрт тобы |
| 6 | Umytar Emespin (Cover) - Alikhan Maks | Ұмытар емеспін - Назар Серик, Байділдә Әбділдаев |
| 7 | Õmir Õzen (Cover) - Shahrizada | Ómіr-Ózen - Taspay |
| 8 | Баяноммай (cover Тото) - Акмаль Холходжаев | Баяноммай - Тото |
| 9 | Ер махаббат (Cover) - Jakenzo | Ер махаббат - Ерлан Тагман |
| 10 | Жаным деші (cover) - Айша Байбосынова | Жаным деші - Гүлнұр Мамбеталиева |
| 11 | Зимние Ливни (cover) - Азиз Балтабекұлы | Зимние ливни - Дана Кентай |
| 12 | Кездесерміз біз әлі! (cover) - Бақытбек Мейрамбекұлы | Кездесерміз біз әлі! - Жаңабай Өтегенов |
| 13 | Кездесу мен қоштасу (cover) - Толағай Қарасаев | Кездесу мен қоштасу - Құрмаш Махан |
| 14 | Келші кұланға - Досымжан Таңатаров | Келші Құланға - Беркут, Аиша |
| 15 | Коз мончогум (COVER) - Айгерим Эшим | Көз моншағым-ай - Рахымжан Жақайым |
| 16 | Көршінің қызы (cover) - Arsen | Көршінің қызы - Тоқтар Серіков |
| 17 | Көршінің қызы (cover) - Дос тобы | Көршінің қызы - Тоқтар Серіков |
| 18 | Ләйләм менің (cover) - Үкітай Ерниязов | Ләйләм менің - Әбдіжаппар Әлқожа |
| 19 | Миллион Қыздар (cover) - Серік Исахан | Миллион қыздар - Ақылбек Жеменей |
| 20 | На белом покрывале января (қазақша cover) - Дамир Сансызбай | На белом покрывале января - С. Васюта и гр. Сладкий сон |
| 21 | Перзент парызы(кавер) - Димаш Оспан | Перзент Парызы - Алтынай Жорабаева |
| 22 | Сүйікті етші (Cover) - QARAKESEK | Сүйікті етші (2018) - Мейрамбек Бесбаев & Kanat Umbetov |
| 23 | Таптым ау сені (cover) - Ernar Amandyq & Ақбота Керімбекова | Таптым-Ау Сені - Kazybek Kuraiysh |
| 24 | Таңғы елес (cover by Айгүл Иманбаева) - Leyla | Таңғы елес (жаңа нұсқа) - Айгүл Иманбаева |
| 25 | Шағала (cover) - Ақтөре Сыздық | Шағала - Мұрат Әбділда |
| 26 | Қара күз (cover) - Ержан Қайратұлы | Saiat Medeuov Qara kuz |
| 27 | Қой күрсінбе (Cover) - Абай Бегей | QOI, KURSINBE - Мархаба Сәби |
| 28 | Қызыл өрік (кавер) - Abik Jeksen | Aqylbek Zemenei Qyzyl orik |
| 29 | Sadraddin Qolymnan usta | Қолымнан ұста - RAMANTAY, BAKONAY |
| 30 | КешYOU - Ризамын | Zhanar Dugalova Rizamyn Turkvizyon |

Түпнұсқасы кітапханада жоқ каверлер (26) — жалған дабылды тексеру үшін теріс сұраныстар:

- Birlik Berik-SÛLU QYZ (cover) - Birlik Berik
- ERKE QYZ (cover) - AUKA
- Joq bol  Жок бол (cover) - Axallek
- Sen (Cover) - Margulan Alin
- Алтыным (cover) - NURGISSA
- Ақ келін (Cover) - Kairat Nurtas
- Бал әнім (cover) - Салтанат Мукушева
- Бар мен жоқ (cover DD) - RaiM
- Биле-биле (cover) - Ақтөре Сыздық
- Бізде ше (cover) - Еркебұлан Тоқтар
- Бір тамшы жас (cover) - TURSYN
- Екеуміз (cover version) - Bars Qaba & Жұпар Садақбаева
- Жаңбыр (cover) - Таңат Абельдинов & Нұрболат Ұзақбай
- Ләйлім ( Аружан & Айды) (cover) - Qytai
- Махаббатымды қабыл ал (cover) - Ernar Aidar
- Мен деп ойла (2017) - Заман тобы
- Мені сүйдің бе шын (cover) - Nurlybek Amanov
- Сен (cover) - Диета.KZ
- Сен үшін (cover) - Айзат Қарабек
- Суретіңе қарап (cover) - Мадияр Тұраров
- Сүйемін (cover) - Асхат Амангелді
- Сүйкімді (cover) - Qytai
- Таңғажайып (cover) - Qarakesek
- Той (cover) - Бағлан Оразалин
- Қоштасу (cover) - Әлия Жүнісова
- Құмған алған (cover) - Алдияр & Азиз, Нұрлан Айханұлы

## Салыстыру кітапханасы (526 ән)

<details>
<summary>Толық тізімді ашу</summary>

1. 1404 2016
2. 16 Qyz - Yenlik, Аль Nasr
3. 2271 2017
4. 24 SAGAT - ALTAIR x ABBI
5. 2670 2017
6. 2748 2017
7. 2RAR Ake
8. 2RAR Men Eshkimdi Suimeimin
9. 2Rar Nege
10. 2Rar Tunmen
11. 2pac Feat. Dr. Dre - California Love
12. 3146 2017
13. 3244 Ninety One Su A
14. 3333 2017
15. 3436 Ninety One 2
16. 3669 Ninety One 201
17. 3742 2017
18. 3801 2017
19. 3826 2017
20. 3904 Ninety One 201
21. 3961 2017
22. 4106 2017
23. 4341 2017
24. 4417 2017
25. 4553 2017
26. 4619 2017
27. 4628 2017
28. 4705 2017
29. 4738 2017
30. 4861 VS 2017
31. 5 Seconds Of Summer - Easier
32. 5 Seconds Of Summer - Teeth
33. 5 Seconds Of Summer feat. Julia Michaels - Lie To Me
34. 8883349815
35. A.C. Reed - She's Fine
36. ADL Xamdam Sobirov Alyp ketti
37. ALEM Kuiim
38. ARO Ozin bil
39. AURORA — Nod-Krai
40. AYREE Asygyn ait
41. AYREE Baraber
42. AYREE J M Q
43. AYREE Minezim solai
44. AYREE Show
45. AZIIa BAQAI Jamilya
46. AZIIa BAQAI Kredit
47. AZIIa BAQAI Neo
48. AZIIa Qanay Qandaisyn Qandai
49. Abdizappar Alqoza Bars Qaba Xattar
50. Abdizappar Alqoza Men seni sagyngandai
51. Abdizappar Alqoza Qyzdarga asemdik zarasady
52. Abdizappar Alqoza Zaman Sagyndym
53. Adele - Rolling In The Deep
54. Adilet Zhaugashar Alisher Bayniyazov Kansha gulder
55. Aerosmith - What Could Have Been Love
56. Aibek BAUYRLARYM
57. Aibek Qaibulla Seni syilady
58. Akmal' — Вечный Великий Любящий
59. Alan Walker - Faded (Sep Remix)
60. Alan Walker feat. Sabrina Carpenter & Farruko - On My Way
61. Alexey Orekhov - Fuse Button
62. Alham Sagynganym Ras
63. Alice Cooper - Poison
64. Aligazy Tortqara Sen menin maxabbatym
65. Almaty - Shiraz Nuratdinov, Inabat Jumaniyazova
66. Ane Brun, Linnea Olsson - Halo
67. Angelucho Copacabana - A Papa No Se Le Hace Eso
68. Anime OST - Nana — a little pain
69. Aqbota Kerimbekova Anamyn
70. Aqbota Kerimbekova Aqtoty Bolsova Otkendi qozgamai aq qoiaiyq
71. Aqbota Kerimbekova Dostar ai
72. Aqbota Kerimbekova Kinalama
73. Aqbota Kerimbekova Oralmadyn
74. Aqbota Kerimbekova Qos maxabbat
75. Aqbota Kerimbekova Sen sagyn
76. Aqbota Kerimbekova Zan azabym
77. Aqylbek Zemenei Qyzyl orik
78. Arctic Monkeys - 505
79. Ariana Grande & Miley Cyrus & Lana Del Rey - Don't Call Me Angel (Charlie’s Angels)
80. Ariana Grande - 7 Rings
81. Ariana Grande - Break Up With Your Girlfriend, I'm Bored
82. Ariana Grande - Breathin
83. Ariana Grande - Thank U, Next
84. Arman Konyr Unaidy magan
85. Asxat Targyn Mariia Magdalena Toi xit
86. Aziia BIBI Aziia Bibi
87. Aziia Bekzan Isaev Shyqpaisyn nege kyieuge
88. Aziia Qanay Aisanam menin
89. Aziia Suidim Seni
90. Azúcar Negra - No soy lo que tú piensas
91. BAYANSULU Aua rai
92. BAYANSULU Sondaiym bar endi
93. BIMO AQ KOILEGIN
94. Bagym Muhitdenova Rimma Ozinmen gana
95. Bamboleo - Con un Canto en el Pecho
96. Bari uaqytsha - Жугунусов Мирас
97. Basement - Covet
98. Beat & Bang - Break it Down (Kroyclub Remix)
99. Beyonce - Crazy In Love (Feat. Jay-Z)
100. Beyonce - Runnin' (Lose It All) [Feat. Beyonce & Arrow Benjamin]
101. Beyonce Feat Jay Z - Deja Vu
102. Beyonce Feat. Shakira - Beautiful Liar
103. Blur - Song 2
104. Bob Margolin - Falling Star
105. Bon Jovi - It's My Life
106. Bright Eyes - Oh Little Town of Bethlehem
107. Britney Spears - Baby One More Time
108. Britney Spears - Born To Make You Happy
109. Britney Spears - Criminal
110. Britney Spears - Gimme More
111. Britney Spears - Toxic
112. Bruno Mars - Grenade
113. Bruno Mars - Talking To The Moon
114. Caesars - Jerk It Out
115. Calvin Harris feat. Pharrell Williams, Katy Perry & Big Sean - Feels
116. Camilla Cabello - Havana
117. Cardi B - Money
118. Chancha Via Circuito - Sueno en Paraguay
119. Chase Atlantic - Friends
120. Chase Atlantic - Into It
121. Chase Atlantic - Like a Rockstar
122. Chase Atlantic - Swim
123. Chris Brown ft. Pitbull - International Love
124. Chris Notz - Wellerman
125. Christina Aguilera feat. C-Mos & Axwell - Something's Got A Hold On Me (Dj Kirillich Mashup)
126. Clean Bandit feat. Zara Larsson - Symphony
127. Cut Copy - Footsteps
128. DARICORN akimmmich Undemedim
129. DJ Snake feat. Justin Bieber - Let Me Love You
130. DJ Snake feat. Selena Gomez, Cardi B & Ozuna - Taki Taki
131. Daft Punk & Pharrell Williams - Get Lucky
132. Dasha - Memo
133. David Guetta feat. Raye - Stay (Don't Go Away)
134. David M. Hanlon - Druid II
135. Diana Ismail Mahabbat kerek
136. Diaz Mussalimov AYREE Eki Jurek
137. Dilnaz Axmadieva feat Makpal Isabekova Qimadyn
138. Doctor Werewolf - Just Go
139. Doja Cat & Tyga - Juicy
140. Doja Cat - Boss Bitch (OST Хищные Птицы)
141. Doja Cat - Candy
142. Doja Cat feat. Gucci Mane - Like That
143. Dosekesh Qozzy BASQA KIM
144. Dosymzan Tanatarov Astana toby Zanbyrda
145. Dosymzan Tanatarov Balausa daurenim
146. Dosymzan Tanatarov Bir korgennen
147. Dosymzan Tanatarov DJ DAKE B Zeldirbaev Appaq qyz
148. Dosymzan Tanatarov DJ DAKE B Zeldirbaev Igigai
149. Dosymzan Tanatarov Meirambek Bespaev Aru qyzdar
150. Dosymzan Tanatarov Saiat Medeuov Munaima dosym
151. Dr. Dre Feat. Snoop Dogg - Still D.R.E.
152. Dua Lipa & BlackPink - Kiss And Make Up
153. Dua Lipa - Don't Start Now
154. Dua Lipa - New Rules
155. Dua Lipa feat. DaBaby - Levitating
156. Duman Sagynyp ulgerdim
157. Dustin Lynch & Ashley Cooke - How You Been
158. ERTEGIM - akimmmich
159. El Gran Combo - La Muerte (Salsa Remix)
160. Elley Duhe - Tangled Heart
161. Elvin Bishop - Country Blues
162. Emile Londonien & FLUPKE - Inner Oath
163. Emin & JONY - Камин
164. Emin - Нежная
165. Erika Scherlin - Do They Know It's Christmas
166. Erin Kinsey & Dylan Marlowe - Say I'm Wrong
167. Erkes Xasen Gul
168. Ernar Aidar Suiikti zarym
169. Ernar Amandyq Ana
170. Ernar Amandyq Aru
171. Ernar Amandyq Zalgyz gul
172. Forbidden Sounds - Contact
173. G-Eazy & Halsey - Him & I
174. Gashygym - Урумбаев Махмуд
175. Gazizkhan Shekerbek RAPSODIYA
176. Gazizkhan Shekerbekov Diana Ismail Sen nedegen adamsyn
177. Gazizxan Sekerbekov Sen zetispei turasyn 2018
178. Gazizxan Sekerbekov Uilenu kerek 2018
179. Gesaffelstein & The Weeknd - Lost In The Fire
180. Gitano - Chiquita Corazon
181. Gov't Mule - Gonna Send You Back To Georgia
182. Grimes - Go
183. Griz & Leo Napier - Barrel Of A Gun
184. Gulnur Orazymbetova Toregali Toreali Bala maxabbat
185. HUNTRIX - Golden (David Guetta Extended Remix)
186. HUNTRIX - What It Sounds Like (STARLYTE Remix)
187. HammAli & Navai - Как Тебя Забыть
188. HammAli And Navai - Пустите Меня На Танцпол
189. Homesick James And His Dusters - Dust My Broom
190. Indira Elubaeva Aqbota Kerimbekova Mumkin emes
191. Isatay La La Gul
192. Janze - Хамдам Собиров
193. Jennifer Lopez - Ain't It Funny
194. Jennifer Lopez - Ain't Your Mama
195. Jennifer Lopez Feat. Pitbull - On The Floor
196. Joan Osborne - One Of Us
197. Joe Cocker - My Father’s Son
198. Jony - Комета
199. Joq demeymen - Inabat Jumaniyazova
200. Jordana Bryant - Rearview
201. Joy Wellboy - Diamond Sky
202. Julia Cole - Love You To Death
203. Justin Bieber - Sorry
204. Justin Timberlake - Cry Me A River
205. Justin Timberlake - Sexy Back (Featuring Timbaland)
206. KANT - Burn (Original Mix)
207. KATSEYE - Animal
208. KATSEYE - Debut
209. KATSEYE - Gabriela
210. KATSEYE - Gnarly
211. Kairat Nurtas Sagym gulim REMIX by R12NURIK
212. Kairat Nurtas Suigendi sende sui zana nusqa
213. Kairat Nurtas Zanar Dugalova Sen meni tusinbedin
214. Kalifarniya Basqasha
215. Kalifarniya Miras Zugunusov Qymbattym
216. Kane Brown & Shania Twain - Boots
217. Kane Scott, Lune - Love Is You
218. KiryshaSempai — Fenа the pirate princess- DANCE MUSIC
219. La Liga Habanera feat. Maikel Dinza - Mezcla perfecta
220. Lady GaGa - Bad Romance
221. Lady Gaga - Abracadabra
222. Lady Gaga - Poker Face
223. Lady Gaga feat. Beyonce - Telephone
224. Lady Gaga feat. Bruno Mars - Die With A Smile
225. Lana Del Rey - Born To Die
226. Lana Del Rey - Young And Beautiful (OST Великий Гэтсби)
227. Laurie Torres - Grace 2
228. Los Hacheros - Timbalaye
229. Los Van Van - Quién no ha dicho una mentira
230. Lounge All Stars - White Christmas
231. Luke Bryan & Luke Combs - Finders Keepers
232. Luluxpo - Inside My Head
233. MYNBAY Ozgeer
234. M Besbaev K Zanabilov S Maigaziev Q Nurtas Z Dugalova A Begei E Esmaxan R Rymbaeva A Duisenov Aspanga qaraimyn
235. Mad Rack - Blue Christmas
236. Madina Saduaqasova Ata Dastur
237. Madina Saduaqasova Maxabbat zalyny Zuldyzdy tunde
238. Madina Saduaqasova Ozdi ozinmen bol
239. Madina Saduaqasova Sen qasan oralasyn
240. Madina Saduaqasova Suigen zurek
241. Madison Beer - Dead
242. Madison Beer - Dear Society
243. Madison Beer - Make You Mine
244. Makpal Isabekova Onaldyn
245. Maqpal Zunisova Aliia Abiken Zyldar ai
246. Mark rod - Жизнь – театр
247. Maroon 5 - Animals
248. Maroon 5 - Sugar
249. Maroon 5 - This Love
250. Maroon 5 feat. Cardi B - Girls Like You (CRAY Remix)
251. Marxaba Sabi Dem Alam
252. Marzan Arapbaeva Aitqym keldi
253. Marzan Arapbaeva Uaqyt emdemeidi
254. Masala Quartet - Im Ahava
255. Maxim Durov Quintet - Idea Generator
256. Meirambek Besbaev Moldir Auelbekova Gasyq arman
257. Meirambek Besbaev Moldir Auelbekova Ozindi kezdestirmesem
258. Meirambek Besbaev Surady seni qustar
259. Melania - What A Wonderful World
260. Michael Burks - Strange Feeling
261. Michael Jackson - Billie Jean
262. Michael Jackson - Black Or White
263. Michael Jackson - Smooth Criminal
264. Michael Jackson - They Don't Care About Us
265. Miley Cyrus - Flowers
266. Milky Chance - Fairytale
267. Miras Zugunusov 2RAR Oilai berem
268. Miras Zugunusov Aspanga
269. Miras Zugunusov BAQYT
270. Miras Zugunusov Jai gana
271. Miras Zugunusov Kazybek Kuraiysh Gasyqpyn
272. Miras Zugunusov Sagyndyn ba
273. Miras Zugunusov Sen gana
274. Miras Zugunusov Sen zhalgyz emessin
275. Miras Zugunusov Senesin be
276. Miras Zugunusov Shekara
277. Miras Zugunusov Son
278. Miras Zugunusov Tamsanamyn
279. Miras Zugunusov Tungi qala
280. MiyaGi & Andy Panda - Minor
281. Moldir Auelbekova Sirkin ai
282. Morgan Wallen - Last Thing You Need
283. Muse - Madness
284. Nana anime OST — Rose
285. Next of Kin - Dimestore Jesus
286. Nickelback - When We Stand Together
287. Nicki Minaj feat. Christopher S & Mike Candys - Starships (Dj Kirillich Mashup)
288. Nico - Round Midnight
289. Ninety One Kaiyrly tun 2016
290. Ninety One Lady 2016
291. Ninety One Qaitadan 2016
292. Ninety One Qalai qaraisyn 2016
293. Ninety One Umytpa 2016
294. Nurbullin Oilaimyn
295. Nurbullin Sen 18 edin
296. Nurbullin Uialasyn
297. Nursultan Nazirbaev Aitshy
298. Ohm Guru - Save A Prayer
299. Ozin Gana - Moldanazar
300. Pain - Shut Your Mouth
301. Papa Roach - Leader Of The Broken Hearts
302. Papik - Staying For Good
303. Pelussje - Pelussje Fear Satan (Andy's Ill Remix)
304. Pharrell Williams - Happy
305. Phosphorescent - Terror in the Canyons
306. PinkPantheress - Boy's A Liar
307. PinkPantheress - Illegal
308. PinkPantheress - Just For Me
309. PinkPantheress feat. Zara Larsson - Stateside
310. Pluko - Never Fade
311. Puerto - DARICORN
312. QOI, KURSINBE - Мархаба Сәби
313. Qairat Baekenov Format band Marzan Arapbaeva Qyzdarmen zigitter
314. Qairat Nurtas Gazizxan Sekerbekov Bota kozderin 2016
315. Qairat Nurtas Gazizxan Sekerbekov Suisen suiem 2016
316. Qairat Nurtas Ne istedin Cover
317. Qalai - ALEM
318. Qanat Umbetov Aiym
319. Qanat Umbetov Aliia Abiken Ata ananyn tilegi
320. Qanat Umbetov Aliia Abiken Eki zuldyz
321. Qanat Umbetov Aliia Abiken Kelem desi
322. Qanat Umbetov Aliia Abiken Maxabbat usin
323. Qanat Umbetov Aliia Abiken Menin altynym
324. Qanat Umbetov Guldei guldei
325. Qanay Auka Baiagydan
326. Qap-Qara - 6ellucci
327. Qyzgaldaq - Досбол Нұрылла, Ilham Joldasbayev
328. RAYE - Where Is My Husband!
329. ROSE feat. Bruno Mars - Apt
330. Raye - Natalie Don't
331. Red Hot Chili Peppers - Californication
332. Rhianna — [S&M]
333. Riahanna — Diamonds
334. Richard Marx & Chris Botti - All I Ever Needed
335. Rihanna — Disturba
336. Rihanna — RB
337. Roza Alqoza Aiauly asyl ana
338. Roza Alqoza Aq bulttar
339. Roza Alqoza Baqytty bol ozin usin
340. Roza Alqoza Do Re Mi 2018
341. Roza Alqoza Dosymzan Tanatarov Orelim olenim
342. Roza Alqoza Fariza
343. Roza Alqoza Iygyna suiep edim basymdy
344. Roza Alqoza Koktem qyzym
345. Roza Alqoza Men seni oilap zurmin 2018
346. Roza Alqoza Moldir Muqanova Baqyttymyn men
347. Roza Alqoza Muratbek Xairolda Koktemnin salqyn samaly
348. Roza Alqoza Qamsy ustarym
349. Roza Alqoza Sagyndym seni
350. Rumi & Jinu & EJAE & Andrew Choi & KPop Demon Hunters Cast - Free
351. SANZHAR Juptar
352. Sabrina Carpenter - Espresso
353. Sabrina Carpenter - Thumbs
354. Sadraddin Aldi
355. Sadraddin Andro Radost
356. Sadraddin Jastyq shaq
357. Sadraddin Menin adamym
358. Sadraddin Qolymnan usta
359. Sadraddin Suraq
360. Sadraddin Umytylmas kun
361. Saiat Medeuov Bizder de gasyq bolganbyz
362. Saiat Medeuov Otan zalgyz Tu zalgyz
363. Saiat Medeuov Qara kuz
364. Saiat Medeuov Solai
365. Saiat Medeuov Xansaiymym
366. Saiat Medeuov Zylaidy zapyraqtar
367. Saja Boys & Andrew Choi & Neckwav & Danny Chung & Kevin Woo & SamUIL Lee & KPop Demon Hunters Cast - Soda Pop
368. Saja Boys & Andrew Choi & Neckwav & Danny Chung & Kevin Woo & SamUIL Lee & KPop Demon Hunters Cast - Your Idol
369. Serik Ibragimov Aidana Medenova Zigitter VS Qyzdar 2018
370. Serik Ibragimov Guldengen Zanaqorgan 2018
371. Serik Ibragimov Janbo
372. Serik Ibragimov Oktem Altaev Zanym OST ZAMANBACK 2
373. Serik Ibragimov Qyz bala 2018
374. Shakira - Waka Waka (Freemasons Club Mix)
375. Shakira - Whenever Wherever
376. Shakira feat. Maluma - Chantaje
377. Shawn Mendes & Camila Cabello - Senorita
378. Shawn Mendes - If I Can't Have You
379. Shawn Mendes - Treat You Better
380. Skitsnygg - Devastation (Owl Vision Remix)
381. Skrillex feat. Sirah & Belmond & Parker - Bangarang (Dj Kirillich Mashup)
382. Smokie - What Can I Do
383. Speakin' 4 - I'll Be Home For Christmas
384. Speakin' 4 - Jingle Bells
385. Stalker Studio - The Christmas Song
386. Sultone - Qolshatyr (Jazz Guitar Version)
387. TURAR Gazizkhan Shekerbekov Sormandai
388. Tamara Asar Suisi meni gana 2019
389. Tate McRae - Greedy
390. Tate McRae - Just Keep Watching (OST Формула-1)
391. Tate McRae - Sports Car
392. Tate McRae - You Broke Me First
393. Taylor Room - Home Is You
394. The Eagles - Hotel California
395. The Weeknd - Blinding Lights
396. The Weeknd - Call Out My Name
397. The Weeknd - The Hills
398. The Weeknd feat. Daft Punk - Starboy
399. Three Days Grace - Chalk Outline
400. Three Days Grace - Expectations
401. Three Days Grace - Happiness
402. Timbaland - The Way I Are
403. Timbaland feat. Dr. Dre & Missy Elliott vs. Justin Timberlake - Bounce (OST Шаг Вперед 2. Улицы)
404. Toregali Toreali Baiqonyr
405. Toregali Toreali Bol zanymda Toi xit
406. Toregali Toreali Omirimnin ornegi Toi xit
407. Toregali Toreali Qaryndasym ai
408. Toregali Toreali Qazaqstan 2014
409. Touchtalk - Just One Lie (Original Mix)
410. Tumar Toby Zhanbolat Erbatyrov Zhazira Baiyrbekova Tugan zer
411. Turar B NDA OZINE SEN
412. Ulangasyr Qami Maxabbat mangi ertegi OST Qyzyl rausan
413. Vlad Soul - Летний джаз
414. WEI & Cotton Duck - Revisit
415. WILLOW - Hell To Pay
416. Wolf Rahm - Сновидение
417. Wolf Rahm - Старый мельник и ячмень
418. Wolfen Technologies - Observance
419. Yenlik Miras Zugunusov ZAQ Sapar AteM Aqsunkar JOL
420. Yenlik Ulukmanapo Sebep
421. Yes Man - Going Down
422. Yungblud & Halsey feat. Travis Barker - 11 Minutes
423. Zach Bryan & Lana Del Rey - Lies
424. Zanar Dugalova Izin korem
425. Zanar Dugalova Sen emes
426. Zanar Dugalova Suiem Zek korem 2018
427. Zanar Dugalova Suiemin desi
428. Zandos Qarzaubai Aidyn Sandibai Bolmai ma
429. Zandos Qarzaubai Zurek Suigenim sen bolmasan suiudin keregi zoq OST ZAMANBACK 2
430. Zara Larsson - Ain't My Fault
431. Zara Larsson - Lush Life
432. Zazira Baiyrbekova Aldi Aldi
433. Zazira Baiyrbekova Qazaq Aruy
434. Zazira Baiyrbekova Uiadan usqan aqquym
435. Zhanar Dugalova Ala ketpedin
436. Zhanar Dugalova Rizamyn Turkvizyon
437. Zhanar Dugalova Uaiymdama
438. Zubanys Zeksenuly Alakolim ai
439. Zubanys Zeksenuly Esine meni algaisyn
440. Zubanys Zeksenuly Qazaqstanym
441. Zubanys Zeksenuly Sagalasy Sardaranyn
442. Zubanys Zeksenuly Suimegender sagynbaidy
443. Zubanys Zeksenuly feat D Nuraxmet Adasyp qalma
444. Zubanys Zeksenuly feat Elena Abdixalyqova Kesir meni
445. Zubanys Zeksenuly feat Marat Imasev Dostar ani
446. Zuldyzai Duisenbieva Bul omir
447. Zuma Abil Maxabbat degen
448. akimmmich BIMO Bagym
449. akon-feat-eminem-smack-that
450. eminem-feat.-rihanna-love-the-way-you-lie
451. eminem-my-name-is
452. eminem-venom
453. riahanna — umbrella
454. zivert-life
455. Ómіr-Ózen - Taspay
456. Алексей Христенко - Autumn
457. Анасы жоқ адамдар - Үкітай Ерниязов
458. Анна Немченко & Mikhail - Чё с нами делает любовь
459. Анна Немченко - Замужем
460. Анна Немченко - Ретровейв
461. Анна Немченко - Танцпол везде
462. Арманда - Сара Амангелді
463. Баяноммай - Тото
464. Баяғы - MYNBAY
465. Дима Билан - Держи
466. Дима Билан - Молния
467. Дима Билан - Я твой номер один
468. Досым бар менің Ақтауда - Рахымжан Жақайым
469. ЕГОР КРИД — Девочка с картинки
470. ЕГОР КРИД — Надо ли
471. ЕГОР КРИД — Самая самая
472. Егор Крид — Будильник
473. Егор Крид — Серцеедка
474. Ер махаббат - Ерлан Тагман
475. Есте сақта - Nurzhan Kermenbayev
476. Жаным деші - Гүлнұр Мамбеталиева
477. Жарығым - Ernar Amandyq
478. Жылайды жапырақ (жаңа нұсқа) (2015) - Aikerim Kalaubaeva
479. Зимние ливни - Дана Кентай
480. Игорь Барановский - Warm
481. Калевала - Проснись во мне Зверь
482. Кездесерміз біз әлі! - Жаңабай Өтегенов
483. Кездесу мен қоштасу - Құрмаш Махан
484. Келші Құланға - Беркут, Аиша
485. КешYOU - Ризамын
486. КешYOU - Қазақ Қыздары
487. Көз моншағым-ай - Рахымжан Жақайым
488. Көреалмайтындар - Мұхтар Түнқатар
489. Көршінің қызы - Тоқтар Серіков
490. Лесьяр - Овсень
491. Ләйләм менің - Әбдіжаппар Әлқожа
492. Менің пенде ғұмырым! - Әбдіжаппар Әлқожа
493. Миллион қыздар - Ақылбек Жеменей
494. Мот & Jony - Лилии
495. Мот - Август Это Ты
496. Мот - Капкан
497. Мот feat. Zivert - Паруса
498. На белом покрывале января - С. Васюта и гр. Сладкий сон
499. Николай Басков & Михаил Казаков - Oh meschina! Tu che a Dio spiegasti l'ali (Lucia di Lammermoor)
500. Николай Басков & Паата Бурчуладзе - Giunto sul passo estremo (Mefistofele)
501. Николай Басков - Recitar! Vesti la giubba (Pagliacci)
502. Николай Басков - Una furtiva lagrima (L'elisir d'amore)
503. Нюша - Выбирать Чудо
504. Нюша - Выше
505. Нюша - Цунами
506. Нюша feat. Артем Качер - Между Нами
507. Перзент Парызы - Алтынай Жорабаева
508. Пламя в нас - Суеверие
509. Сварга - Ни лиц, ни имён
510. Сен келерсiң бір күні - МузАрт тобы
511. Сен керексің - Дариға Бадықова, Олжас Абай
512. Сенсің - Gazizkhan Shekerbekov, Бота Алимхан
513. Серебро - Я Тебя Не Отдам
514. Сол бір сезім - Syrym Isabaev
515. Сорлы Жүрек - BYTANAT, Monny
516. Сүйікті етші (2018) - Мейрамбек Бесбаев & Kanat Umbetov
517. Таптым-Ау Сені - Kazybek Kuraiysh
518. Таңғы елес (жаңа нұсқа) - Айгүл Иманбаева
519. Топольников Оркестр - Люси
520. Уәде Қайда？ - Төреғали Төреәлі
521. Хат жазып тұршы - Ұланғасыр Қами
522. Шағала - Мұрат Әбділда
523. джаз дилла - Дама
524. Қолымнан ұста - RAMANTAY, BAKONAY
525. Ұмытар емеспін - Назар Серик, Байділдә Әбділдаев
526. Ұмытуға бола ма - Жандос Қаржаубай

</details>
