"""Одна обновляемая строка терминала на модель."""
import shutil
import sys
import time
from threading import Event, Thread


def elapsed(seconds):
    """seconds — длительность в секундах (float). Возвращает строку ММ:СС или Ч:ММ:СС."""
    minutes,sec=divmod(int(seconds),60)
    hours,minute=divmod(minutes,60)
    return (f'{hours}:' if hours else '')+f'{minute:02}:{sec:02}'


def bar(done,total):
    """done и total — число завершённых и запланированных попыток (int). Возвращает шкалу str."""
    filled=10*done//total
    return '['+'█'*filled+'·'*(10-filled)+']'


class Progress:
    """Состояние одного тега. Таймер показывает реальное ожидание, без оценки длины генерации."""

    def __init__(self,index,count,model,rounds):
        """index — номер модели от 1, count — всего моделей, rounds — число пар (int).
        model — имя тега str. Создаёт пустой счётчик для этого тега.
        """
        self.prefix=f'[{index}/{count}] '+''.join(c for c in model if c.isprintable())
        self.rounds=rounds
        self.total=2*rounds
        self.correct=[0,0]
        self.done=[0,0]
        self.error=''
        self.errors=0
        self.notice=''
        self.start=time.monotonic()
        self.tty=sys.stdout.isatty()

    def line(self,step='',final=False):
        """step — текст текущего вопроса str, final — признак итога bool. Возвращает строку str."""
        n=sum(self.done)
        score=f'{sum(self.correct)}/{n}' if n else '—'
        groups='  '.join(f'{name} {self.correct[i]}/{self.done[i]}' for i,name in enumerate(('без','с')))
        duration=elapsed(time.monotonic()-self.start)
        prefix=self.prefix
        status=f'Итог {score}' if final else f'верно {score}'
        full=f'{prefix}  {bar(n,self.total)} {n}/{self.total}  {status}  {groups}  {step or duration}'
        if self.error and final:
            skipped=self.total-n-self.errors
            completed=f'{status}  {groups}  ' if n else ''
            full=f'{prefix}  {completed}ошибок {self.errors} · {self.error} · пропущено {skipped}'
        width=shutil.get_terminal_size((120,24)).columns-1
        if not self.tty or len(full)<=width:
            return full
        compact=f'  {status}  {groups}  {duration}' if final else f'  {n}/{self.total}  {status}  {step}'
        if self.error and final:
            compact=f'  {status}  {self.error} · пропущено {skipped}' if n else f'  {self.error} · пропущено {skipped}'
        room=max(8,width-len(compact))
        if len(prefix)>room:
            prefix=prefix[:room-1]+'…'
        return (prefix+compact)[:width]

    def waiting(self,number,target):
        """number — номер раунда int, target — вопрос «с» (True) или «без» (False).
        Возвращает функцию без аргументов для остановки таймера текущего запроса.
        """
        started=time.monotonic()
        stop=Event()
        def draw():
            """Обновляет текущую строку до остановки. Возвращает None."""
            while not stop.is_set():
                tick=time.monotonic()-started
                step=f"{number}/{self.rounds} {'с' if target else 'без'} {'⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'[int(tick*5)%10]} {elapsed(tick)}"
                print('\r\033[2K'+self.line(self.notice or step),end='',flush=True)
                stop.wait(.2)
        if not self.tty:
            return stop.set
        worker=Thread(target=draw,daemon=True)
        worker.start()
        def finish():
            """Останавливает и дожидается отрисовки. Возвращает None."""
            stop.set()
            worker.join()
        return finish

    def record(self,row):
        """row — словарь попытки bench.grade. Обновляет счётчики и возвращает None."""
        if row['protocol']=='api_error':
            self.errors+=1
            self.error=row.get('error','API')
            return
        t=int(row['target'])
        self.done[t]+=1
        self.correct[t]+=int(row['passed'])

    def finish(self):
        """Оставляет одну итоговую строку на модель. Возвращает None."""
        print(('\r\033[2K' if self.tty else '')+self.line(final=True),flush=True)
