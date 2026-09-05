from django.db import migrations, models
import django.core.validators
import django.db.models.deletion
from django.conf import settings


class Migration(migrations.Migration):

    dependencies = [
        ('basemodel', '0002_documentanalysis_analysis_report'),
    ]

    operations = [
        migrations.AlterField(
            model_name='userprofile',
            name='role',
            field=models.CharField(blank=True, choices=[('student', 'Student'), ('ta', 'Teaching Assistant'), ('admin', 'Admin')], default='student', max_length=64, null=True),
        ),
        migrations.AlterField(
            model_name='griceweights',
            name='user',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.CASCADE, related_name='grice_weights', to=settings.AUTH_USER_MODEL),
        ),
        migrations.AddField(
            model_name='griceweights',
            name='is_global',
            field=models.BooleanField(default=True),
        ),
        migrations.AddField(
            model_name='griceweights',
            name='note',
            field=models.TextField(blank=True, default=''),
        ),
        migrations.AddField(
            model_name='vivaquestion',
            name='status',
            field=models.CharField(choices=[('draft', 'Draft'), ('submitted', 'Submitted'), ('locked', 'Locked'), ('marked', 'Marked'), ('overridden', 'Overridden')], default='draft', max_length=20),
        ),
        migrations.AddField(
            model_name='vivaquestion',
            name='ai_score',
            field=models.FloatField(blank=True, null=True, validators=[django.core.validators.MinValueValidator(0.0), django.core.validators.MaxValueValidator(10.0)]),
        ),
        migrations.AddField(
            model_name='vivaquestion',
            name='ta_override_score',
            field=models.FloatField(blank=True, null=True, validators=[django.core.validators.MinValueValidator(0.0), django.core.validators.MaxValueValidator(10.0)]),
        ),
        migrations.AddField(
            model_name='vivaquestion',
            name='locked_at',
            field=models.DateTimeField(blank=True, null=True),
        ),
    ]
