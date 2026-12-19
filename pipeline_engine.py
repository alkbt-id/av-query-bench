"""Small interpreter over a fixed synthetic snapshot. Only predefined relational operations."""
from copy import deepcopy
from itertools import chain, islice
import re
import signal

from pipeline_validate import PipelineError, describe, label, validate

SCHEMA = dict(id='text', name='text', user='text', hardware='array', software='array')
MAX_KEYS = 250000
MAX_ROWS = 3000000
CACHE_ROWS = 5000


def unique(rows, index, op, fields):
    """rows yields tuples ordered by fields (tuple of column names). index (int)
    is the one-based step number and op (str) the set operation.
    Yield first occurrences in input order.
    """
    seen=set()
    for row in rows:
        if row not in seen:
            if len(seen)>=MAX_KEYS:
                hint = ('List fewer comparison columns in distinct.fields if possible.'
                        if op == 'distinct' else
                        'Use select on both inputs to keep only the comparison columns.')
                if len(fields) == 1:
                    hint = 'Narrow the input before this step or process disjoint subsets separately.'
                raise PipelineError('Too many distinct rows in a set operation',
                    f'step {index} ({op}): exceeded the limit of {MAX_KEYS} unique rows. '
                    f'Whole rows are compared across [{", ".join(fields)}]. {hint}')
            seen.add(row)
            yield row


def transform(rows, fields, step, right, index, *, array_field=False):
    """rows yields tuples ordered by fields (tuple of names). step is a validated
    operation dict. right is an optional iterator of tuples in matching order.
    index (int) is the one-based step position. array_field (bool) enables
    elementwise handling of the target field for filter, lower and trim.
    Yield tuples following the output schema.
    """
    op=step['op']
    if op=='select':
        indices=[fields.index(k) for k in step['fields']]
        for row in rows:
            yield tuple(row[i] for i in indices)
    elif op in ('distinct','union'):
        yield from unique(chain(rows,right) if op=='union' else rows, index, op, fields)
    elif op in ('intersect','difference'):
        keys=set(unique(right, index, op, fields))
        for row in unique(rows, index, op, fields):
            if (row in keys)==(op=='intersect'):
                yield row
    else:
        i=fields.index(step['field'])
        if op=='filter':
            value=step['value']
            test=step['test']
            if test=='in':
                predicate=set(value).__contains__
            elif test=='matches':
                predicate=re.compile(value,re.I|re.S).search
            elif test=='contains':
                predicate=lambda text: value in text
            else:
                predicate=lambda text: text==value
            negate=step.get('negate',False)
            for row in rows:
                field_value=row[i]
                matched=any(predicate(element) for element in field_value) if array_field else bool(predicate(field_value))
                if matched!=negate:
                    yield row
        else:
            for row in rows:
                x=row[i]
                if op=='expand':
                    for element in x:
                        yield row[:i]+(element,)+row[i+1:]
                    continue
                if op=='split':
                    value=tuple(x.split(step['separator']))
                elif op in ('lower','trim'):
                    convert=str.lower if op=='lower' else str.strip
                    value=tuple(map(convert,x)) if array_field else convert(x)
                else:
                    raise ValueError('Invalid transformation')
                yield row[:i]+(value,)+row[i+1:]


def software_items(value, titles):
    """value is a station's raw multiline string or pre-parsed list/tuple of strings.
    titles (dict[str, str]) shares repeated titles within this inventory.
    Return a hashable tuple of nonblank names in source order, retaining duplicates.
    """
    if isinstance(value, str):
        value = value.splitlines()
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise ValueError('Expected software as multiline text or an array of strings')
    return tuple(titles.setdefault(v, v) for v in value if v.strip())


class Engine:
    """Session-private handles. Large results retain plans rather than millions of copied rows."""
    def __init__(self,cards,*,legacy_distinct=False,legacy_text=False,inspect_progress=False,whole_arrays=False,array_mode=False,compact_pages=False,require_title_inspection=False):
        """cards is an ordered list of station dictionaries with id, name, user
        (strings), hardware (list of strings), software (text or list of names).
        legacy_text (bool) keeps the raw text for archived runs.
        legacy_distinct (bool) also restores the original whole-row distinct.
        whole_arrays (bool) restores array-as-a-whole comparison in explicit distinct.
        array_mode (bool) enables elementwise filter, lower and trim on array fields
        and disallows the explicit expansion step.
        inspect_progress (bool) counts row positions returned for the requested
        fields of each dataset, independently within this session.
        compact_pages (bool) allows 256 rows per inspection of a dataset with a
        single text column. Other datasets use 20 rows per page.
        require_title_inspection (bool) requires inspecting standalone software
        titles before filtering the software field with contains or matches.
        Initialize session state and return None.
        """
        self.legacy_distinct=legacy_distinct
        self.whole_arrays=whole_arrays
        self.array_mode=array_mode
        self.compact_pages=compact_pages
        self.require_title_inspection=require_title_inspection
        self.software_titles_inspected=False
        self.reviewed = {} if inspect_progress else None
        titles = {}
        raw = legacy_text or legacy_distinct
        self.rows=[(r['id'],r['name'],r['user'],tuple(r['hardware']),
                    r['software'] if raw else software_items(r['software'], titles)) for r in cards]
        self.schemas={'all':SCHEMA.copy()}
        if raw:
            self.schemas['all']['software']='text'
        self.counts={'all':len(cards)}
        self.plans={}
        self.cache={'all':self.rows}
        self.submitted=None

    def read(self,handle):
        """handle is a validated dataset name. Return an iterable of immutable ordered tuples."""
        if handle in self.cache:
            return iter(self.cache[handle])
        return self.pipeline(*self.plans[handle])

    def pipeline(self,source,steps):
        """source (str) is a dataset handle. steps (list[dict]) contains validated
        operations in execution order. Return an iterator of row tuples ordered
        by the output schema. Explicit distinct expands selected arrays in field
        order before retaining first occurrences, unless whole_arrays is set.
        """
        schema=self.schemas[source]
        fields=tuple(schema)
        arrays={name for name,kind in schema.items() if kind=='array'}
        rows=self.read(source)
        for index,step in enumerate(steps, 1):
            right=None
            if 'dataset' in step:
                handle=step['dataset']
                right=transform(self.read(handle),tuple(self.schemas[handle]),
                                {'op':'select','fields':fields},None,index)
            op=step['op']
            if op=='distinct' and 'fields' in step:
                rows=transform(rows,fields,{'op':'select','fields':step['fields']},None,index)
                fields=tuple(step['fields'])
                if not self.whole_arrays:
                    for name in fields:
                        if name in arrays:
                            rows=transform(rows,fields,{'op':'expand','field':name},None,index)
                            arrays.remove(name)
            rows=transform(rows,fields,step,right,index,
                           array_field=self.array_mode and step.get('field') in arrays)
            if op=='select':
                fields=tuple(step['fields'])
            elif op=='split':
                arrays.add(step['field'])
            elif op=='expand':
                arrays.remove(step['field'])
        return rows

    def error_result(self, action, exc):
        """action is the attempted JSON tool object, exc the caught exception.
        Return a dict with one English error string for the model and journal.
        """
        if isinstance(exc, PipelineError):
            return {'error': exc.feedback[:512]}
        if not isinstance(action, dict):
            action = {}
        source = action.get('dataset')
        fields = self.schemas.get(source, {}) if isinstance(source, str) else {}
        hints = {
            'Unknown dataset': f'Unknown dataset {label(source)}. Choose a handle from: {", ".join(self.schemas)}.',
            'Invalid offset': f'inspect.offset must be an integer from 0 to {MAX_ROWS}.',
            'Invalid fields': f'inspect.fields must be a nonempty array of unique names from: {describe(fields)}.',
            'Expected original station id column': f'submit requires id. Available: {describe(fields)}. Use a dataset retaining the original id.',
            'Result exceeds row budget': f'query output exceeds {MAX_ROWS} rows. Reduce the output inside the pipeline.',
            'Unknown operation or argument': 'Use query(dataset, steps), inspect(dataset, offset, fields) or submit(dataset). Remove unsupported arguments.',
        }
        if str(exc) in ('Invalid call', 'Invalid arguments') or not isinstance(exc, (ValueError, TimeoutError)):
            return {'error': 'Use query, inspect or submit with a JSON object. Put op only inside query steps.'}
        return {'error': (hints.get(str(exc), str(exc)) or 'Invalid operation')[:512]}

    def execute(self,action):
        """action is a JSON object with op and named arguments. Return the descriptor,
        projected page or submitted count as a dict. Must run on the main thread.
        """
        if not isinstance(action,dict):
            raise ValueError('Expected an object')
        op=action.get('op')
        keys={'query':{'op','dataset','steps'},'inspect':{'op','dataset','offset','fields'},
              'submit':{'op','dataset'}}
        if not isinstance(op,str) or op not in keys or action.keys()-keys[op]:
            raise ValueError('Unknown operation or argument')
        source=action.get('dataset','all' if op=='query' else None)
        if not isinstance(source,str) or source not in self.schemas:
            raise ValueError('Unknown dataset')
        if signal.getitimer(signal.ITIMER_REAL)[0]:
            raise RuntimeError('Real timer already in use')

        def timeout(signum,frame):
            """signum and frame are supplied by Python. Raise TimeoutError."""
            raise TimeoutError('Collection operation exceeded 30 seconds')

        previous=signal.signal(signal.SIGALRM,timeout)
        try:
            signal.setitimer(signal.ITIMER_REAL,30)
            return self.dispatch(op,source,action)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,previous)

    def dispatch(self,op,source,action):
        """op and source are allowed strings. action is a dict. Return the tool response dict."""
        fields=self.schemas[source]
        if op=='query':
            steps=deepcopy(action.get('steps'))
            schema=validate(steps,fields,self.schemas,legacy_distinct=self.legacy_distinct,
                            whole_arrays=self.whole_arrays,array_mode=self.array_mode)
            if self.require_title_inspection and not self.software_titles_inspected:
                for index, step in enumerate(steps, 1):
                    if (step['op'] == 'filter' and step['field'] == 'software'
                            and step['test'] in ('contains', 'matches')):
                        raise PipelineError(
                            'Software pattern filter before inspecting individual titles',
                            f'step {index} (filter): inspect individual software titles before using '
                            'contains or matches on software. A guessed pattern can miss relevant '
                            'products or match unrelated ones. Run query on all with '
                            'steps [{"op":"distinct","fields":["software"]}], then inspect its '
                            'result with fields ["software"]. Use the observed titles to revise '
                            'and retry the filter.',
                        )
            data=self.pipeline(source,steps)
            first=list(islice(data,CACHE_ROWS+1))
            count=len(first)
            if count>CACHE_ROWS:
                for count,_ in enumerate(data,count+1):
                    if count>MAX_ROWS:
                        raise ValueError('Result exceeds row budget')
            handle=f'd{len(self.schemas)}'
            self.plans[handle]=(source,steps)
            if count<=CACHE_ROWS:
                self.cache[handle]=first
            self.schemas[handle]=schema
            self.counts[handle]=count
            return dict(dataset=handle,count=count,fields=list(schema))
        if op=='submit':
            if 'id' not in fields:
                raise ValueError('Expected original station id column')
            index=list(fields).index('id')
            self.submitted={row[index] for row in self.read(source)}
            return dict(count=len(self.submitted))
        offset=action.get('offset',0)
        names=action.get('fields',list(fields))
        if type(offset)!=int or not 0<=offset<=MAX_ROWS:
            raise ValueError('Invalid offset')
        if not isinstance(names,list) or not names or any(
                not isinstance(k,str) or k not in fields for k in names) or len(set(names))!=len(names):
            raise ValueError('Invalid fields')
        page_size = 256 if self.compact_pages and len(fields) == 1 and "text" in fields.values() else 20
        end = offset + page_size
        rows=[]
        for row in islice(self.read(source),offset,end):
            obj=dict(zip(fields,row))
            rows.append({k:list(obj[k]) if isinstance(obj[k],tuple) else obj[k] for k in names})
        total=self.counts[source]
        result = dict(rows=rows,offset=offset,total=total,next_offset=end if end<total else None)
        if self.require_title_inspection and names == ['software'] and rows and fields['software'] == 'text':
            self.software_titles_inspected=True
        if self.reviewed is not None:
            # Only record positions actually returned. Handles are immutable.
            seen = self.reviewed.setdefault(source, {})
            for key in names:
                seen.setdefault(key, set()).update(range(offset, offset + len(rows)))
            reviewed = len(set.intersection(*(seen[key] for key in names)))
            result.update(reviewed=reviewed, remaining=total-reviewed)
        return result
